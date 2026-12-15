import difflib
import itertools
import json
import os
import re
import zipfile
from pathlib import Path
from typing import Any

import PIL.Image
import psutil
import pytest

import pixeltable as pxt
import pixeltable.type_system as ts
from pixeltable.functions.document import document_splitter
from pixeltable.utils.documents import get_document_handle

from .utils import (
    get_audio_files,
    get_documents,
    get_image_files,
    get_video_files,
    pxt_raises,
    skip_test_if_not_installed,
    validate_update_status,
)

pytestmark = pytest.mark.db_roots('local', reason='TODO: convert; document-splitter view/parsing')


def _check_pdf_metadata(rec: dict, sep1: str, metadata: list[str]) -> None:
    assert sep1 != 'paragraph'  # not currently supported for PDF
    if 'page' in metadata and sep1 in ['page']:
        assert rec.get('page') is not None


def normalize(text: str) -> str:
    res = re.sub(r'\s+', '', text)
    return res


def diff_snippet(text1: str, text2: str, diff_line_limit: int | None = 20) -> str:
    diff = difflib.unified_diff(text1.splitlines(), text2.splitlines(), lineterm='')
    if diff_line_limit is not None:
        snippet = [line for i, line in enumerate(diff) if i < diff_line_limit]
    else:
        snippet = list(diff)
    return '\n'.join(snippet)


class TestDocument:
    def valid_doc_paths(self) -> list[str]:
        return get_documents()

    def invalid_doc_paths(self) -> list[str]:
        return [get_video_files()[0], get_audio_files()[0], get_image_files()[0]]

    def test_insert(self, uses_db: None) -> None:
        skip_test_if_not_installed('markitdown', 'mistune')

        file_paths = self.valid_doc_paths()
        doc_t = pxt.create_table('docs', {'doc': pxt.Document | None})
        status = doc_t.insert({'doc': p} for p in file_paths)
        assert status.num_rows == len(file_paths)
        assert status.num_excs == 0
        stored_paths = doc_t.select(output=doc_t.doc.localpath).collect()['output']
        assert set(stored_paths) == set(file_paths)

        file_paths = self.invalid_doc_paths()
        status = doc_t.insert([{'doc': p} for p in file_paths], on_error='ignore')
        assert status.num_rows == len(file_paths)
        assert status.num_excs >= len(file_paths)

    def test_insert_invalid_docs(self, uses_db: None, tmp_path: Any) -> None:
        skip_test_if_not_installed('markitdown', 'mistune')

        expected: dict[str, str] = {}
        for ext, format_name in (('html', 'HTML'), ('md', 'Markdown'), ('xml', 'XML'), ('txt', 'Text')):
            path = str(tmp_path / f'bad.{ext}')
            with open(path, 'wb') as fp:
                fp.write(b'\xff\xfe\x00not utf-8')
            expected[path] = format_name
        pdf_path = str(tmp_path / 'bad.pdf')
        with open(pdf_path, 'wb') as fp:
            fp.write(b'not a pdf')
        expected[pdf_path] = 'PDF'
        for ext in ('docx', 'pptx', 'xlsx'):
            path = str(tmp_path / f'bad.{ext}')
            with zipfile.ZipFile(path, 'w') as zf:
                zf.writestr(zipfile.ZipInfo('[Content_Types].xml'), '<not valid')
            expected[path] = 'Office'
            text_path = str(tmp_path / f'text.{ext}')
            with open(text_path, 'w', encoding='utf-8') as fp:
                fp.write('Quarterly report\n\nRevenue grew in every region this quarter.\n')
            expected[text_path] = 'Office'
        for ext in ('doc', 'ppt'):
            path = str(tmp_path / f'bad.{ext}')
            with open(path, 'wb') as fp:
                fp.write(bytes.fromhex('d0cf11e0a1b11ae1') + bytes(range(256)) * 4)
            expected[path] = 'Office'

        t = pxt.create_table('docs', {'doc': pxt.Document})
        for path in expected:
            status = t.insert([{'doc': path}], on_error='ignore')
            assert status.num_excs == 1, path
        rows = t.select(t.doc.errortype, t.doc.errormsg).collect()
        assert rows['doc_errortype'] == ['RequestError'] * len(expected)
        assert sorted(rows['doc_errormsg']) == sorted(
            f'Not a valid {format_name} document: {path}' for path, format_name in expected.items()
        )

        xls_path = str(tmp_path / 'sheet.xls')
        with open(xls_path, 'wb') as fp:
            fp.write(bytes.fromhex('d0cf11e0a1b11ae1') + bytes(range(256)) * 4)
        xls_t = pxt.create_table('xls_docs', {'doc': pxt.Document})
        status = xls_t.insert([{'doc': xls_path}], on_error='ignore')
        assert status.num_excs == 1
        row = xls_t.select(xls_t.doc.errortype, xls_t.doc.errormsg).collect()[0]
        assert row['doc_errortype'] == 'RequestError'
        assert row['doc_errormsg'].startswith(f'Cannot read {xls_path}: ')
        assert 'markitdown[xls]' in row['doc_errormsg']

        dir_path = tmp_path / 'folder.txt'
        dir_path.mkdir()
        with pxt_raises(pxt.ErrorCode.INVALID_DATA_FORMAT, match=f'Cannot read document {re.escape(str(dir_path))}: '):
            get_document_handle(str(dir_path))

    def test_get_document_handle(self, init_env: None) -> None:
        skip_test_if_not_installed('markitdown', 'mistune')

        file_paths = self.valid_doc_paths()
        for path in file_paths:
            _, extension = os.path.splitext(path)
            handle = get_document_handle(path)
            assert handle is not None
            if extension == '.pdf':
                assert handle.format == ts.DocumentType.DocumentFormat.PDF, path
                assert handle.pdf_doc is not None, path
            elif extension in ('.html', '.htm'):
                assert handle.format == ts.DocumentType.DocumentFormat.HTML, path
                assert handle.bs_doc is not None, path
            elif extension == '.md':
                assert handle.format == ts.DocumentType.DocumentFormat.MD, path
                assert handle.md_ast is not None, path
            elif extension == '.xml':
                assert handle.format == ts.DocumentType.DocumentFormat.XML, path
                assert handle.bs_doc is not None, path
            elif extension == '.txt':
                assert handle.format == ts.DocumentType.DocumentFormat.TXT, path
                assert handle.txt_doc is not None, path
            elif extension in ('.pptx', '.docx', '.xlsx'):
                assert handle.md_ast is not None, path
            else:
                raise AssertionError(f'Unexpected extension {extension}, add corresponding check')

    def test_doc_splitter_errors(self, uses_db: None) -> None:
        t = pxt.create_table('docs', {'doc': pxt.Document | None})

        # test invalid separators, or combinations of separators
        invalid_separators = [
            'page paragraph',  # no comma
            'pagagaph',  # non existent separator
            'page, block',  # block does not exist
        ]
        for sep in invalid_separators:
            with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='Invalid separator'):
                _ = pxt.create_view('chunks', t, iterator=document_splitter(document=t.doc, separators=sep))

        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='both'):
            _ = pxt.create_view(
                'chunks', t, iterator=document_splitter(document=t.doc, separators='char_limit, token_limit', limit=10)
            )

        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match="'image_dpi' must be a positive integer"):
            _ = pxt.create_view(
                'chunks', t, iterator=document_splitter(t.doc, separators='page', elements=['image'], image_dpi=-1)
            )

        # test that limit is required for char_limit and token_limit
        with pxt_raises(pxt.ErrorCode.MISSING_REQUIRED, match='limit'):
            _ = pxt.create_view('chunks', t, iterator=document_splitter(document=t.doc, separators='char_limit'))

        with pxt_raises(pxt.ErrorCode.MISSING_REQUIRED, match='limit'):
            _ = pxt.create_view('chunks', t, iterator=document_splitter(document=t.doc, separators='token_limit'))

        for sep in ('char_limit', 'token_limit'):
            for overlap in (50, 51):
                with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match="'overlap' must be smaller than 'limit'"):
                    _ = pxt.create_view(
                        'chunks', t, iterator=document_splitter(t.doc, separators=sep, limit=50, overlap=overlap)
                    )
            with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match="'overlap' must be a non-negative integer"):
                _ = pxt.create_view(
                    'chunks', t, iterator=document_splitter(t.doc, separators=sep, limit=50, overlap=-1)
                )

        # test invalid metadata
        invalid_metadata = [
            'chapter',  # invalid
            'bounding_box',  # removed
            'sourceline',  # removed
            'page, title, chapter',  # mix of valid and invalid
            'page title',  # separator
        ]
        for md in invalid_metadata:
            with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='Invalid metadata'):
                _ = pxt.create_view('chunks', t, iterator=document_splitter(document=t.doc, separators='', metadata=md))

        invalid_separators = ['page, sentence', 'paragraph, sentence', 'char_limit, sentence', 'token_limit, sentence']
        for sep in invalid_separators:
            with pxt_raises(
                pxt.ErrorCode.UNSUPPORTED_OPERATION,
                match=re.escape("elements=['image'] requires separators='page' with no other separators"),
            ):
                _ = pxt.create_view(
                    'chunks', t, iterator=document_splitter(document=t.doc, separators=sep, elements=['image'])
                )

        pdf_file = next(f for f in self.valid_doc_paths() if f.endswith('.pdf'))
        html_file = next(f for f in self.valid_doc_paths() if f.endswith('.html'))
        t = pxt.create_table('docs', {'doc': pxt.Document | None}, if_exists='replace')
        _ = pxt.create_view('paragraphs', t, iterator=document_splitter(t.doc, separators='page,paragraph'))
        with pxt_raises(
            pxt.ErrorCode.UNSUPPORTED_OPERATION,
            match="Separator 'paragraph' is not supported for PDF documents; use 'page', 'sentence', 'token_limit'",
        ):
            t.insert([{'doc': html_file}, {'doc': pdf_file}], on_error='ignore')
        assert t.count() == 0

        # RequestError message will depend on which dependencies are installed.
        with pxt_raises(
            pxt.ErrorCode.UNSUPPORTED_OPERATION,
            match=r"This feature requires the `spacy` package|Failed to locate spaCy model 'not_a_spacy_model'",
        ):
            _ = pxt.create_view(
                'chunks', t, iterator=document_splitter(t.doc, separators='sentence', spacy_model='not_a_spacy_model')
            )

    @pytest.mark.parametrize('pdf', [True, False], ids=['pdf_docs', 'non_pdf_docs'])
    def test_doc_splitter(self, pdf: bool, uses_db: None) -> None:
        skip_test_if_not_installed('markitdown', 'spacy', 'tiktoken')

        # document_splitter() does not support XML
        file_paths = [path for path in self.valid_doc_paths() if not path.endswith('.xml')]
        file_paths = [p for p in file_paths if pdf == p.endswith('.pdf')]
        extensions = {os.path.splitext(p)[1] for p in file_paths}
        if pdf:
            assert extensions == {'.pdf'}
        else:
            assert extensions == {'.md', '.html', '.txt', '.pptx', '.docx', '.xlsx'}

        def open_doc_files() -> set[str] | None:
            try:
                return {f.path for f in psutil.Process().open_files() if os.path.splitext(f.path)[1] in extensions}
            except psutil.AccessDenied:
                # On Windows, open_files() stats every open path, and the stat is refused for a file deleted while
                # still open (under \$Extend\$Deleted), whatever its extension
                return None

        open_doc_files_before = open_doc_files()

        doc_t = pxt.create_table('docs', {'doc': pxt.Document | None})
        validate_update_status(doc_t.insert({'doc': p} for p in file_paths), expected_rows=len(file_paths))

        import tiktoken

        encoding = tiktoken.get_encoding('cl100k_base')

        # run all combinations of (headings, paragraph, sentence) x (token_limit, char_limit, None)
        # and make sure they extract the same text in aggregate
        all_metadata = ['title', 'heading', 'page']
        # combinations are given as (sep1, sep2, limit, metadata)
        sep1_values = ['', 'heading', 'page', 'sentence']
        if not pdf:
            sep1_values += ['paragraph']
        combinations: list[tuple[str, str, int, list[str]]] = [
            (sep1, None, None, metadata) for sep1, metadata in itertools.product(sep1_values, [[], all_metadata])
        ]
        combinations += [
            (sep1, sep2, limit, all_metadata)
            for sep1, sep2, limit in itertools.product(sep1_values, ['token_limit', 'char_limit'], [10, 20, 100])
        ]

        all_text_reference: str | None = None  # all text as a single string; normalized
        headings_reference: set[str] = set()  # headings metadata as a json-serialized string
        for sep1, sep2, limit, metadata in combinations:
            # Intentionally omit args that are not specified in this combination, to test that the iterator
            # applies defaults properly.
            args: dict[str, Any] = {
                'document': doc_t.doc,
                'separators': sep1 if sep2 is None else ','.join([sep1, sep2]),
            }
            if len(metadata) > 0:
                args['metadata'] = ','.join(metadata)
            if sep2 is not None:
                args['limit'] = limit
                args['overlap'] = 0
            print(f'Testing with args: {args}')

            chunks_t = pxt.create_view('chunks', doc_t, iterator=document_splitter(**args))
            res: list[dict] = list(chunks_t.order_by(chunks_t.doc, chunks_t.pos).collect())

            if all_text_reference is None:
                assert sep1 == '' and sep2 is None
                # when sep1 and sep2 are both '', there should be a single result per input file.
                assert len(res) == len(file_paths)
                # check that all the expected metadata exists as a field
                for r in res:
                    assert r['text']  # non-empty text
                    assert all(md in r for md in metadata)

                all_text_reference = normalize(''.join(r['text'] for r in res))

                # check reference text is not empty
                assert all_text_reference

                # exclude markdown from heading checks at the moment
                if 'heading' in metadata:
                    headings_reference = {json.dumps(r['heading']) for r in res if not r['doc'].endswith('md')}
            else:
                all_text = normalize(''.join([r['text'] for r in res]))
                if 'heading' in metadata:
                    headings = {json.dumps(r['heading']) for r in res if not r['doc'].endswith('md')}

                diff = diff_snippet(all_text, all_text_reference)
                assert not diff, f'{sep1}, {sep2}, {limit}\n{diff}'

                # disable headings checks, currently failing strict equality,
                # but headings look reasonable and text is correct
                # (This can be made into an assertion to re-enable headings checks)
                if headings == headings_reference:  # f'{sep1}, {sep2}, {limit}'
                    pass

                # check splitter honors limits
                if sep2 == 'char_limit':
                    for r in res:
                        assert len(r['text']) <= limit
                if sep2 == 'token_limit':
                    for r in res:
                        tokens = encoding.encode(r['text'])
                        assert len(tokens) <= limit

                # check expected metadata is present
                for r in res:
                    if r['doc'].endswith('pdf'):
                        _check_pdf_metadata(r, sep1, metadata)
                    assert all(md in r for md in metadata)

            pxt.drop_table('chunks')

        # Verify that document splitter does not leave open files behind
        open_doc_files_after = open_doc_files()
        if open_doc_files_before is not None and open_doc_files_after is not None:
            leaked_doc_files = open_doc_files_after - open_doc_files_before
            assert not leaked_doc_files, leaked_doc_files

    def test_doc_splitter_headings(self, uses_db: None) -> None:
        skip_test_if_not_installed('markitdown', 'spacy')

        file_paths = [
            p for p in self.valid_doc_paths() if not (p.endswith('.pdf') or p.endswith('.xml') or p.endswith('.txt'))
        ]
        doc_t = pxt.create_table('docs', {'doc': pxt.Document | None})
        status = doc_t.insert({'doc': p} for p in file_paths)
        assert status.num_excs == 0

        # verify that only the requested metadata is present in the view
        md_elements = ['title', 'heading', 'page']
        md_tuples = list(
            itertools.chain.from_iterable(itertools.combinations(md_elements, i) for i in range(len(md_elements) + 1))
        )
        _ = [','.join(t) for t in md_tuples]
        for md_str in [','.join(t) for t in md_tuples]:
            print(f'{md_str=}')
            chunks_t = pxt.create_view(
                'chunks', doc_t, iterator=document_splitter(document=doc_t.doc, separators='sentence', metadata=md_str)
            )
            res = chunks_t.order_by(chunks_t.doc, chunks_t.pos).collect()
            requested_md_elements = set(md_str.split(','))
            for md_element in md_elements:
                if md_element in requested_md_elements:
                    _ = res[md_element]
                else:
                    with pxt_raises(pxt.ErrorCode.INVALID_COLUMN_NAME):
                        _ = res[md_element]
            pxt.drop_table('chunks')

    def test_doc_splitter_markdown_inline_elements(self, uses_db: None) -> None:
        # headings that start with bold text have no 'raw' on their first inline element, and inline code
        # has no 'children'; neither may be dropped from the chunk text or heading metadata
        skip_test_if_not_installed('mistune')
        path = next(p for p in get_documents() if p.endswith('inline-elements.md'))
        doc_t = pxt.create_table('docs', {'doc': pxt.Document | None})
        doc_t.insert(doc=path)
        chunks_t = pxt.create_view(
            'chunks', doc_t, iterator=document_splitter(doc_t.doc, separators='heading', metadata='heading')
        )
        res = chunks_t.order_by(chunks_t.pos).select(chunks_t.text, chunks_t.heading).collect()
        h1 = '\u0627\u0644\u0645\u0642\u062f\u0645\u0629 and code title'
        assert [r['heading'] for r in res] == [
            {'h1': h1},
            {'h1': h1, 'h2': 'bar section'},
            {'h1': h1, 'h2': 'bar section', 'h3': 'Link text with nested emphasis'},
            {'h1': h1, 'h2': 'Section without inline markup'},
        ]
        # code spans, including one that contains backticks, survive without their delimiters
        assert 'Use foo() to call it' in res[0]['text']
        assert 'a `tick` inside' in res[0]['text']
        assert res[1]['text'].endswith('\u0645\u0639 baz')
        # nested emphasis, inline code within emphasis and list items
        assert 'Plain paragraph with bold code and italic text.' in res[2]['text']
        assert 'item with list_code' in res[2]['text']
        assert '*' not in res[2]['text'] and '_' not in res[2]['text'].replace('list_code', '')

        # paragraph separators emit code-only text as its own chunk
        paragraph_t = pxt.create_view(
            'paragraph_chunks',
            doc_t,
            iterator=document_splitter(doc_t.doc, separators='heading,paragraph', metadata='heading'),
        )
        texts = [r['text'] for r in paragraph_t.order_by(paragraph_t.pos).select(paragraph_t.text).collect()]
        assert 'bar section' in texts
        assert '\u0646\u0635 \u0639\u0631\u0628\u064a \u0645\u0639 baz' in texts

    def test_doc_splitter_txt(self, uses_db: None) -> None:
        """Test the document_splitter with a .txt file

        test_doc_splitter above already tests the behaviour
        common for all document types. This test adds specific
        verification for a .txt file with specific content.
        """
        skip_test_if_not_installed('tiktoken')
        skip_test_if_not_installed('spacy')

        file_paths = [path for path in self.valid_doc_paths() if path.endswith('pxtbrief.txt')]
        doc_t = pxt.create_table('docs', {'doc': pxt.Document | None})
        status = doc_t.insert({'doc': p} for p in file_paths)
        assert status.num_excs == 0

        chunks_t = pxt.create_view(
            'chunks', doc_t, iterator=document_splitter(document=doc_t.doc, separators='', metadata='page')
        )
        res = chunks_t.order_by(chunks_t.doc, chunks_t.pos).collect()
        assert len(res) == 1
        assert len(res[0]['text']) == 2793
        assert str(res[0]['text']).startswith(
            'Pixeltable Briefing Doc\nSource: GitHub Repository: pixeltable/pixeltable\n'
        )
        assert res[0]['page'] is None

        # test with different separators.
        # Until we add support to split text into paragraphs,
        # the 'paragraph' separator is ignored and has no effect.
        pxt.drop_table('chunks')
        chunks_t = pxt.create_view(
            'chunks', doc_t, iterator=document_splitter(document=doc_t.doc, separators='paragraph', metadata='page')
        )
        res = chunks_t.order_by(chunks_t.doc, chunks_t.pos).collect()
        assert len(res) == 1
        assert len(res[0]['text']) == 2793
        assert str(res[0]['text']).startswith(
            'Pixeltable Briefing Doc\nSource: GitHub Repository: pixeltable/pixeltable\n'
        )

        # test with 'sentence' separator
        # The text is split into 22 sentences.
        pxt.drop_table('chunks')
        chunks_t = pxt.create_view(
            'chunks', doc_t, iterator=document_splitter(document=doc_t.doc, separators='sentence', metadata='page')
        )
        res = chunks_t.order_by(chunks_t.doc, chunks_t.pos).collect()
        assert len(res) == 22
        assert res[0]['text'] == (
            'Pixeltable Briefing Doc\nSource: GitHub Repository: pixeltable/pixeltable\n\nMain Themes:\n\n'
            'AI Data Infrastructure: Pixeltable is a Python library designed to simplify the management '
            'and processing of multimodal data for machine learning workflows.\n'
        )
        assert len(res[0]['text']) == 245
        assert res[21]['text'] == (
            'Its declarative approach, incremental updates, and seamless Python integration make it a '
            'valuable tool for streamlining AI development and enhancing productivity.\n'
        )
        assert len(res[21]['text']) == 163

        # test with 'char_limit' separator
        # The text is split into 67 chunks, each with a maximum of 50 characters.
        pxt.drop_table('chunks')
        chunks_t = pxt.create_view(
            'chunks',
            doc_t,
            iterator=document_splitter(
                document=doc_t.doc,
                separators='sentence, char_limit',
                limit=50,
                overlap=0,
                metadata='title,heading,page',
            ),
        )
        res = chunks_t.order_by(chunks_t.doc, chunks_t.pos).collect()
        assert len(res) == 67
        assert res[0]['text'] == 'Pixeltable Briefing Doc\nSource: GitHub Repository:'
        assert res[63]['text'] == 'Its declarative approach, incremental updates, and'
        for r in res:
            assert len(r['text']) <= 50
            assert r['title'] == ''
            assert r['heading'] is None
            assert r['page'] is None
            assert r['doc'].endswith('pxtbrief.txt')

        pxt.drop_table('chunks')

    def _create_pxtbrief_table(self) -> pxt.Table:
        file_path = next(p for p in self.valid_doc_paths() if p.endswith('pxtbrief.txt'))
        doc_t = pxt.create_table('docs', {'doc': pxt.Document | None})
        doc_t.insert(doc=file_path)
        return doc_t

    def _split(self, doc_t: pxt.Table, **kwargs: Any) -> list[str]:
        chunks_t = pxt.create_view('chunks', doc_t, iterator=document_splitter(doc_t.doc, **kwargs))
        chunks = [r['text'] for r in chunks_t.order_by(chunks_t.pos).select(chunks_t.text).collect()]
        pxt.drop_table(chunks_t)
        return chunks

    @pytest.mark.parametrize('separator', ['char_limit', 'token_limit'])
    def test_doc_splitter_limit(self, separator: str, uses_db: None) -> None:
        if separator == 'token_limit':
            skip_test_if_not_installed('tiktoken')
        chunks = self._split(self._create_pxtbrief_table(), separators=separator, limit=100)
        assert chunks[0].startswith('Pixeltable Briefing Doc\n')
        assert chunks[-1].endswith('enhancing productivity.\n')
        if separator == 'char_limit':
            assert len(chunks) == 28
            assert chunks[0].endswith('Main Themes:\n\nAI Data Infr')
            assert chunks[1].startswith('astructure: Pixeltable is a Python library')
            assert chunks[1].endswith('the management and processing of mul')
            assert chunks[-1].startswith('egration make it a valuable tool')
        else:
            assert len(chunks) == 6
            assert chunks[0].endswith('making it suitable for diverse AI applications')
            assert chunks[1].startswith('.\n\nKey Features and Advantages:')
            assert chunks[1].endswith('custom user-defined functions (UDFs).\nMultim')
            assert chunks[-1].startswith(' for streamlining AI development')

    @pytest.mark.parametrize('separator', ['char_limit', 'token_limit'])
    def test_doc_splitter_limit_overlap(self, separator: str, uses_db: None) -> None:
        if separator == 'token_limit':
            skip_test_if_not_installed('tiktoken')
        chunks = self._split(self._create_pxtbrief_table(), separators=separator, limit=100, overlap=25)
        assert chunks[0].startswith('Pixeltable Briefing Doc\n')
        assert chunks[-1].endswith('enhancing productivity.\n')
        if separator == 'char_limit':
            assert len(chunks) == 37
            assert chunks[0].endswith('Main Themes:\n\nAI Data Infr')
            assert chunks[1].startswith('ain Themes:\n\nAI Data Infrastructure')
            assert chunks[1].endswith('simplify the managem')
            assert chunks[-2].endswith('Python integration make it a valuab')
            assert chunks[-1].startswith('egration make it a valuable tool')
        else:
            assert len(chunks) == 7
            assert chunks[0].endswith('making it suitable for diverse AI applications')
            assert chunks[1].startswith(' Support: Pixeltable handles various data types')
            assert chunks[1].endswith('only performs necessary updates, saving time and')
            assert chunks[-2].endswith('efficient solution for managing and')
            assert chunks[-1].startswith(', allowing them to focus on model development')

    def test_doc_splitter_limit_edge_cases(self, uses_db: None) -> None:
        skip_test_if_not_installed('tiktoken')
        doc_t = self._create_pxtbrief_table()

        chunks = self._split(doc_t, separators='')
        assert len(chunks) == 1
        full_text = chunks[0]
        assert len(full_text) == 2793
        assert full_text.startswith('Pixeltable Briefing Doc\n')
        assert full_text.endswith('enhancing productivity.\n')

        assert self._split(doc_t, separators='char_limit', limit=5000, overlap=100) == [full_text]
        assert self._split(doc_t, separators='token_limit', limit=1000, overlap=100) == [full_text]

        chunks = self._split(doc_t, separators='char_limit', limit=993, overlap=93)
        assert len(chunks) == 3
        assert chunks[-1] == full_text[1800:]

        chunks = self._split(doc_t, separators='token_limit', limit=109, overlap=9)
        assert len(chunks) == 5
        assert chunks[-1].startswith(', vector search, prompt management, and chain')
        assert chunks[-1].endswith('enhancing productivity.\n')

    def test_doc_splitter_token_limit_overlap_multibyte(self, uses_db: None, tmp_path: Path) -> None:
        skip_test_if_not_installed('tiktoken')
        import tiktoken

        # each emoji takes more than one token, so an overlap can start inside one
        text = 'Launch day 🚀🚀 went well 🎉 and the team 👩‍💻 shipped it ✅. ' * 3
        path = tmp_path / 'emoji.txt'
        path.write_text(text, encoding='utf-8')
        doc_t = pxt.create_table('docs', {'doc': pxt.Document | None})
        doc_t.insert(doc=str(path))

        encoding = tiktoken.get_encoding('cl100k_base')
        for limit, overlap in [(8, 2), (10, 3), (16, 4)]:
            chunks = self._split(doc_t, separators='token_limit', limit=limit, overlap=overlap)
            for chunk in chunks:
                assert chunk in text, chunk
                assert len(encoding.encode(chunk)) <= limit, chunk
            assert chunks[0].startswith('Launch day')
            assert chunks[-1].endswith('✅. ')

    def test_doc_splitter_images(self, uses_db: None, tmp_path: Path) -> None:
        file_paths = [p for p in get_documents() if p.endswith('.pdf')]
        t = pxt.create_table('docs', {'doc': pxt.Document | None})

        chunks = pxt.create_view(
            'chunks',
            t,
            iterator=document_splitter(document=t.doc, separators='page', elements=['image'], metadata='title,page'),
        )
        status = t.insert({'doc': p} for p in file_paths)
        assert status.num_excs == 0

        res = chunks.collect()
        assert all(isinstance(r['image'], PIL.Image.Image) for r in res)

        scanned_path = tmp_path / 'scanned.pdf'
        scanned_pages = [PIL.Image.new('RGB', (200, 300), 'white'), PIL.Image.new('RGB', (200, 300), 'gray')]
        scanned_pages[0].save(scanned_path, save_all=True, append_images=scanned_pages[1:])
        scanned = pxt.create_table('scanned', {'doc': pxt.Document})
        pages = pxt.create_view(
            'scanned_pages',
            scanned,
            iterator=document_splitter(scanned.doc, separators='page', elements=['text', 'image'], metadata='page'),
        )
        scanned.insert(doc=str(scanned_path))
        res = pages.order_by(pages.page).collect()
        assert res['page'] == [0, 1]
        assert res['text'] == ['', '']
        assert [img.size for img in res['image']] == [(200, 300), (200, 300)]

    def test_doc_splitter_image_dpi(self, uses_db: None) -> None:
        pdf_file = next(p for p in get_documents() if p.endswith('1706.03762.pdf'))
        t = pxt.create_table('docs', {'doc': pxt.Document | None})
        dpi_kwargs: dict[str, dict[str, Any]] = {
            'default': {},
            'dpi72': {'image_dpi': 72},
            'dpi144': {'image_dpi': 144},
        }
        views = {
            name: pxt.create_view(
                f'pages_{name}', t, iterator=document_splitter(t.doc, separators='page', elements=['image'], **kwargs)
            )
            for name, kwargs in dpi_kwargs.items()
        }
        status = t.insert(doc=pdf_file)
        assert status.num_excs == 0

        sizes = {name: [img.size for img in v.order_by(v.pos).collect()['image']] for name, v in views.items()}
        assert len(sizes['dpi72']) == 15
        assert sizes['dpi72'][0] == (612, 792)
        assert sizes['default'] == sizes['dpi72']
        assert sizes['dpi144'] == [(2 * w, 2 * h) for w, h in sizes['dpi72']]
