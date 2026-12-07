import sys
import sysconfig
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import pixeltable as pxt
import pixeltable.type_system as ts

from ..conftest import SampleFileServer
from ..utils import (
    SAMPLE_IMAGE_FILE_PATH,
    ReloadTester,
    get_audio_files,
    get_image_files,
    get_sentences,
    get_video_files,
    pxt_raises,
    reload_catalog,
    rerun_on_network_error,
    skip_test_if_no_config,
    skip_test_if_not_installed,
    validate_update_status,
)

pytestmark = pytest.mark.db_roots('local', reason='UDF/integration test')


def test_clip_infers_shape_from_config(uses_db: None, tmp_path: Path) -> None:
    skip_test_if_not_installed('transformers')
    from transformers import CLIPConfig

    from pixeltable.functions.huggingface import clip

    CLIPConfig(projection_dim=37).save_pretrained(tmp_path)
    t = pxt.create_table('test_tbl', {'text': pxt.String, 'img': pxt.Image | None})
    t.add_computed_column(text_embedding=clip(t.text, model_id=str(tmp_path)))
    t.add_computed_column(image_embedding=clip(t.img, model_id=str(tmp_path)))
    columns = t.get_metadata()['columns']
    assert columns['text_embedding']['type_'] == repr(ts.ArrayType((37,), ts.FloatType()))
    assert columns['image_embedding']['type_'] == repr(ts.ArrayType((37,), ts.FloatType(), nullable=True))


def skip_test_if_no_sam3() -> None:
    # a config that pins an older torch (eg, whisperx's) resolves a transformers that predates SAM 3
    import transformers

    if not hasattr(transformers, 'Sam3Model'):
        pytest.skip(f'SAM 3 is not available in transformers {transformers.__version__}')


@pytest.mark.resource_intensive  # Downloads Hugging Face models
@pytest.mark.xdist_group('large_model')
@rerun_on_network_error()
@pytest.mark.skipif(sysconfig.get_platform() == 'linux-aarch64', reason='Not supported on Linux ARM')
class TestHuggingface:
    def test_hf_function(self, uses_db: None) -> None:
        skip_test_if_no_config('token', 'hf')
        skip_test_if_not_installed('sentence_transformers')
        from pixeltable.functions.huggingface import sentence_transformer

        t = pxt.create_table('test_tbl', {'input': pxt.String | None, 'bool_col': pxt.Bool | None})
        model_id = 'intfloat/e5-large-v2'
        t.add_computed_column(e5=sentence_transformer(t.input, model_id=model_id))
        sents = get_sentences()
        status = t.insert({'input': s, 'bool_col': True} for s in sents)
        assert status.num_rows == len(sents)
        assert status.num_excs == 0

        # verify handling of constant params
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='parameter model_id must be a constant value'):
            t.add_computed_column(e5_2=sentence_transformer(t.input, model_id=t.input))
        with pxt_raises(
            pxt.ErrorCode.INVALID_ARGUMENT, match='parameter normalize_embeddings must be a constant value'
        ):
            t.add_computed_column(
                e5_2=sentence_transformer(t.input, model_id=model_id, normalize_embeddings=t.bool_col)
            )

        # make sure this doesn't cause an exception
        # TODO: is there some way to capture the output?
        t.describe()

    def test_sentence_transformer(self, uses_db: None, reload_tester: ReloadTester) -> None:
        skip_test_if_no_config('token', 'hf')
        skip_test_if_not_installed('sentence_transformers')
        from pixeltable.functions.huggingface import sentence_transformer

        t = pxt.create_table('test_tbl', {'input': pxt.String | None})
        sents = get_sentences(10)
        status = t.insert({'input': s} for s in sents)
        assert status.num_rows == len(sents)
        assert status.num_excs == 0

        # run multiple models one at a time in order to exercise batching
        model_ids = ['sentence-transformers/all-mpnet-base-v2', 'BAAI/bge-reranker-base']
        num_dims = [768, 768]
        for idx, model_id in enumerate(model_ids):
            col_name = f'embed{idx}'
            t.add_computed_column(
                **{col_name: sentence_transformer(t.input, model_id=model_id, normalize_embeddings=True)}
            )
            assert t._get_schema()[col_name].is_array_type()

        def verify_row(row: dict[str, Any]) -> None:
            for idx, (_, d) in enumerate(zip(model_ids, num_dims)):
                assert row[f'embed{idx}'].shape == (d,)

        verify_row(t.tail(1)[0])

        # execution still works after reload
        _ = reload_tester.run_query(t.select().order_by(t.input))
        reload_tester.run_reload_test()

        t = pxt.get_table('test_tbl')
        status = t.insert({'input': s} for s in sents)
        assert status.num_rows == len(sents)
        assert status.num_excs == 0
        verify_row(t.tail(1)[0])

    def test_cross_encoder(self, uses_db: None) -> None:
        skip_test_if_no_config('token', 'hf')
        skip_test_if_not_installed('sentence_transformers')
        from pixeltable.functions.huggingface import cross_encoder

        t = pxt.create_table('test_tbl', {'input': pxt.String | None})
        sents = get_sentences(10)
        status = t.insert({'input': s} for s in sents)
        assert status.num_rows == len(sents)
        assert status.num_excs == 0

        # run multiple models one at a time in order to exercise batching
        model_ids = ['cross-encoder/ms-marco-MiniLM-L-6-v2', 'cross-encoder/ms-marco-TinyBERT-L-2-v2']
        for idx, model_id in enumerate(model_ids):
            col_name = f'embed{idx}'
            t.add_computed_column(**{col_name: cross_encoder(t.input, t.input, model_id=model_id)})
            assert t._get_schema()[col_name] == ts.FloatType(nullable=True)

        def verify_row(row: dict[str, Any]) -> None:
            for idx in range(len(model_ids)):
                assert isinstance(row[f'embed{idx}'], float)

        verify_row(t.tail(1)[0])

        # execution still works after reload
        reload_catalog()
        t = pxt.get_table('test_tbl')
        status = t.insert({'input': s} for s in sents)
        assert status.num_rows == len(sents)
        assert status.num_excs == 0
        verify_row(t.tail(1)[0])

    def test_clip(self, uses_db: None) -> None:
        skip_test_if_no_config('token', 'hf')
        skip_test_if_not_installed('transformers')
        from pixeltable.functions.huggingface import clip

        t = pxt.create_table('test_tbl', {'text': pxt.String | None, 'img': pxt.Image | None})
        num_rows = 10
        sents = get_sentences(num_rows)
        imgs = get_image_files()[:num_rows]
        status = t.insert({'text': text, 'img': img} for text, img in zip(sents, imgs))
        assert status.num_rows == len(sents)
        assert status.num_excs == 0

        # run multiple models one at a time in order to exercise batching
        model_ids = ['openai/clip-vit-base-patch32', 'laion/CLIP-ViT-B-32-laion2B-s34B-b79K']
        for idx, model_id in enumerate(model_ids):
            col_name = f'embed_text{idx}'
            t.add_computed_column(**{col_name: clip(t.text, model_id=model_id)})
            assert t._get_schema()[col_name].is_array_type()
            col_name = f'embed_img{idx}'
            t.add_computed_column(**{col_name: clip(t.img, model_id=model_id)})
            assert t._get_schema()[col_name].is_array_type()

        def verify_row(row: dict[str, Any]) -> None:
            for idx, _ in enumerate(model_ids):
                assert row[f'embed_text{idx}'].shape == (512,)
                assert row[f'embed_img{idx}'].shape == (512,)

        verify_row(t.tail(1)[0])

        # execution still works after reload
        reload_catalog()
        t = pxt.get_table('test_tbl')
        status = t.insert({'text': text, 'img': img} for text, img in zip(sents, imgs))
        assert status.num_rows == len(sents)
        assert status.num_excs == 0
        verify_row(t.tail(1)[0])

    def test_detr_for_object_detection(self, uses_db: None, sample_file_server: SampleFileServer) -> None:
        skip_test_if_no_config('token', 'hf')
        skip_test_if_not_installed('transformers')
        from pixeltable.functions.huggingface import detr_for_object_detection
        from pixeltable.utils import coco

        t = pxt.create_table('test_tbl', {'img': pxt.Image | None})
        t.add_computed_column(
            detect=detr_for_object_detection(t.img, model_id='facebook/detr-resnet-50', threshold=0.8)
        )
        t.add_computed_column(featured_object=t.detect.label_text[0])
        status = t.insert(img=sample_file_server.url(SAMPLE_IMAGE_FILE_PATH))
        assert status.num_rows == 1
        assert status.num_excs == 0
        result = t.select(t.detect).collect()[0]['detect']
        assert 'orange' in result['label_text']
        assert 'bowl' in result['label_text']
        assert 'broccoli' in result['label_text']
        label_text = {coco.COCO_2017_CATEGORIES[i] for i in result['labels']}
        assert 'orange' in label_text
        assert 'bowl' in label_text
        assert 'broccoli' in label_text
        # Test appropriate typing
        assert t.get_metadata()['columns']['featured_object']['type_'] == 'String | None'

    def test_detr_for_segmentation(self, uses_db: None, sample_file_server: SampleFileServer) -> None:
        skip_test_if_no_config('token', 'hf')
        skip_test_if_not_installed('transformers')
        from pixeltable.functions.huggingface import detr_for_segmentation

        t = pxt.create_table('test_tbl', {'img': pxt.Image | None})
        t.add_computed_column(
            seg=detr_for_segmentation(t.img, model_id='facebook/detr-resnet-50-panoptic', threshold=0.5)
        )
        status = t.insert(img=sample_file_server.url(SAMPLE_IMAGE_FILE_PATH))
        assert status.num_rows == 1
        assert status.num_excs == 0
        res = t.select(height=t.img.height, width=t.img.width).collect()[0]
        height, width = res['height'], res['width']
        result = t.select(t.seg).collect()[0]['seg']
        assert 'segmentation' in result
        assert 'segments_info' in result
        assert isinstance(result['segmentation'], np.ndarray)
        assert result['segmentation'].shape == (height, width)
        assert isinstance(result['segments_info'], list)
        assert len(result['segments_info']) > 0
        assert 'label_text' in result['segments_info'][0]

    def test_sam3_for_segmentation(self, uses_db: None, sample_file_server: SampleFileServer) -> None:
        skip_test_if_not_installed('transformers', 'torchvision')
        skip_test_if_no_sam3()
        from huggingface_hub import get_token

        if get_token() is None:
            pytest.skip('Skipping SAM 3 test: facebook/sam3 is gated and no Hugging Face token is configured')
        from pixeltable.functions.huggingface import sam3_for_segmentation

        t = pxt.create_table('test_tbl', {'img': pxt.Image | None})
        t.add_computed_column(seg=sam3_for_segmentation(t.img, text='orange', threshold=0.3))
        status = t.insert(img=sample_file_server.url(SAMPLE_IMAGE_FILE_PATH))
        assert status.num_rows == 1
        assert status.num_excs == 0

        res = t.select(height=t.img.height, width=t.img.width).collect()[0]
        height, width = res['height'], res['width']
        result = t.select(t.seg).collect()[0]['seg']
        assert 'scores' in result
        assert 'boxes' in result
        assert 'masks' in result
        assert isinstance(result['scores'], np.ndarray)
        assert isinstance(result['boxes'], np.ndarray)
        assert isinstance(result['masks'], np.ndarray)
        n = len(result['scores'])
        assert n > 0, 'Expected SAM 3 to find at least one "orange" instance in the sample image'
        assert result['scores'].shape == (n,)
        assert result['boxes'].shape == (n, 4)
        assert result['masks'].shape == (n, height, width)
        assert result['masks'].dtype == np.bool_
        for box in result['boxes']:
            assert len(box) == 4
            x1, y1, x2, y2 = box
            assert x1 < x2
            assert y1 < y2
        for score in result['scores']:
            assert 0.0 <= score <= 1.0

    def test_sam_automatic_mask_generation(self, uses_db: None, sample_file_server: SampleFileServer) -> None:
        skip_test_if_not_installed('transformers')
        skip_test_if_no_sam3()
        from huggingface_hub import get_token

        if get_token() is None:
            pytest.skip('Skipping SAM 3 test: facebook/sam3 is gated and no Hugging Face token is configured')
        from pixeltable.functions.huggingface import sam_automatic_mask_generation

        t = pxt.create_table('test_tbl', {'img': pxt.Image | None})
        t.add_computed_column(seg=sam_automatic_mask_generation(t.img, points_per_crop=16))
        status = t.insert(img=sample_file_server.url(SAMPLE_IMAGE_FILE_PATH))
        assert status.num_rows == 1
        assert status.num_excs == 0

        res = t.select(height=t.img.height, width=t.img.width).collect()[0]
        height, width = res['height'], res['width']
        result = t.select(t.seg).collect()[0]['seg']
        assert 'scores' in result
        assert 'boxes' in result
        assert 'masks' in result
        assert isinstance(result['scores'], np.ndarray)
        assert isinstance(result['boxes'], np.ndarray)
        assert isinstance(result['masks'], np.ndarray)
        n = len(result['scores'])
        assert n > 0, 'Expected SAM 3 to segment at least one object in the sample image'
        assert result['scores'].shape == (n,)
        assert result['boxes'].shape == (n, 4)
        assert result['masks'].shape == (n, height, width)
        assert result['masks'].dtype == np.bool_
        for box in result['boxes']:
            x1, y1, x2, y2 = box
            assert x1 <= x2
            assert y1 <= y2
        for score in result['scores']:
            assert 0.0 <= score <= 1.0

    def test_sam3_for_segmentation_invalid_args(self, uses_db: None, sample_file_server: SampleFileServer) -> None:
        skip_test_if_not_installed('transformers', 'torchvision')
        skip_test_if_no_sam3()
        from pixeltable.functions.huggingface import sam3_for_segmentation

        t = pxt.create_table('test_tbl', {'img': pxt.Image | None})
        t.insert(img=sample_file_server.url(SAMPLE_IMAGE_FILE_PATH))

        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='At least one of'):
            t.add_computed_column(seg=sam3_for_segmentation(t.img))

        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='input_boxes_labels'):
            t.add_computed_column(
                seg=sam3_for_segmentation(t.img, input_boxes=[[1.0, 2.0, 3.0, 4.0]], input_boxes_labels=[1, 0])
            )

    def test_sam3_for_video_segmentation(self, uses_db: None) -> None:
        skip_test_if_not_installed('transformers', 'torchvision')
        skip_test_if_no_sam3()
        from huggingface_hub import get_token

        if get_token() is None:
            pytest.skip('Skipping SAM 3 test: facebook/sam3 is gated and no Hugging Face token is configured')
        from pixeltable.functions.huggingface import sam3_for_video_segmentation
        from pixeltable.functions.video import clip

        video_path = next(f for f in get_video_files() if f.endswith('bangkok_half_res.mp4'))
        t = pxt.create_table('test_tbl', {'video': pxt.Video | None})
        v = pxt.create_view(
            'test_view', t, iterator=sam3_for_video_segmentation(t.video, text=['car'], max_frame_num_to_track=2)
        )
        validate_update_status(t.insert(video=video_path), expected_rows=4)

        results = v.select(v.pos, v.frame, v.object_ids, v.labels, v.scores, v.boxes, v.masks).order_by(v.pos).collect()
        assert len(results) == 3  # frames 0..max_frame_num_to_track
        object_ids_per_frame = []
        for row in results:
            frame = row['frame']
            assert frame.size == (640, 360)
            n = len(row['object_ids'])
            assert n > 0, 'Expected SAM 3 to track at least one "car" in the sample video'
            assert row['object_ids'].shape == (n,)
            assert row['labels'].shape == (n,)
            assert all(label == 'car' for label in row['labels'].tolist())
            assert row['scores'].shape == (n,)
            assert row['boxes'].shape == (n, 4)
            assert row['masks'].shape == (n, frame.height, frame.width)
            assert row['masks'].dtype == np.bool_
            object_ids_per_frame.append(set(row['object_ids'].tolist()))
        # object ids are stable across frames: every frame shares at least one tracked object with the first
        assert all(len(ids & object_ids_per_frame[0]) > 0 for ids in object_ids_per_frame[1:])

        # An explicit fps is forwarded to the underlying frame_iterator: a 2-second clip sampled at 2 fps
        # yields 4 frames.
        t.add_computed_column(short_clip=clip(t.video, start_time=0.0, duration=2.0))
        v_fps = pxt.create_view(
            'test_view_fps', t, iterator=sam3_for_video_segmentation(t.short_clip, text=['car'], fps=2.0)
        )
        assert v_fps.count() == 4

    def test_sam3_for_segmentation_no_detections(self, uses_db: None, sample_file_server: SampleFileServer) -> None:
        skip_test_if_not_installed('transformers', 'torchvision')
        skip_test_if_no_sam3()
        from huggingface_hub import get_token

        if get_token() is None:
            pytest.skip('Skipping SAM 3 test: facebook/sam3 is gated and no Hugging Face token is configured')
        from pixeltable.functions.huggingface import sam3_for_segmentation
        from pixeltable.functions.vision import overlay_segmentation

        t = pxt.create_table('test_tbl', {'img': pxt.Image | None})
        # threshold=1.0 guarantees zero detections (scores never exceed 1.0)
        t.add_computed_column(seg=sam3_for_segmentation(t.img, text='orange', threshold=1.0))
        t.add_computed_column(viz=overlay_segmentation(t.img, t.seg.masks))
        validate_update_status(t.insert(img=sample_file_server.url(SAMPLE_IMAGE_FILE_PATH)), expected_rows=1)

        res = t.select(t.seg, t.viz, height=t.img.height, width=t.img.width).collect()[0]
        result = res['seg']
        assert result['scores'].shape == (0,)
        assert result['boxes'].shape == (0, 4)
        # empty masks match the image dimensions, so downstream consumers like overlay_segmentation work
        assert result['masks'].shape == (0, res['height'], res['width'])
        assert res['viz'].size == (res['width'], res['height'])

    def test_vit_for_image_classification(self, uses_db: None, sample_file_server: SampleFileServer) -> None:
        skip_test_if_no_config('token', 'hf')
        skip_test_if_not_installed('transformers')
        from pixeltable.functions.huggingface import vit_for_image_classification

        t = pxt.create_table('test_tbl', {'img': pxt.Image | None})
        t.add_computed_column(
            img_class=vit_for_image_classification(t.img, model_id='google/vit-base-patch16-224', top_k=3)
        )
        validate_update_status(t.insert(img=sample_file_server.url(SAMPLE_IMAGE_FILE_PATH)), expected_rows=1)
        result = t.select(t.img_class).collect()[0]['img_class']
        assert result['labels'] == [962, 935, 937]
        assert result['label_text'] == ['meat loaf, meatloaf', 'mashed potato', 'broccoli']

    @pytest.mark.skipif(sys.version_info >= (3, 13), reason='Not working on Python 3.13+')
    def test_speech2text_for_conditional_generation(self, uses_db: None) -> None:
        skip_test_if_no_config('token', 'hf')
        skip_test_if_not_installed('sentencepiece', 'transformers')
        from pixeltable.functions.huggingface import speech2text_for_conditional_generation

        t = pxt.create_table('test_tbl', {'audio': pxt.Audio | None})
        audio_file = next(
            file for file in get_audio_files() if file.endswith('jfk_1961_0109_cityuponahill-excerpt.flac')
        )
        t.add_computed_column(
            transcription=speech2text_for_conditional_generation(t.audio, model_id='facebook/s2t-small-librispeech-asr')
        )
        t.add_computed_column(
            translation=speech2text_for_conditional_generation(
                t.audio, model_id='facebook/s2t-medium-mustc-multilingual-st', language='fr'
            )
        )

        validate_update_status(t.insert(audio=audio_file), expected_rows=1)
        result = t.collect()
        assert 'administration' in result['transcription'][0]
        assert 'construire' in result['translation'][0]

    def test_text_generation(self, uses_db: None) -> None:
        skip_test_if_no_config('token', 'hf')
        skip_test_if_not_installed('transformers')
        from pixeltable.functions.huggingface import text_generation

        t = pxt.create_table('test_tbl', {'prompt': pxt.String | None})
        test_prompts = ['The weather today is', 'The capital of France is']

        t.add_computed_column(
            completion=text_generation(
                t.prompt, model_id='Qwen/Qwen3-0.6B', model_kwargs={'temperature': 0.5, 'max_length': 150}
            )
        )

        validate_update_status(t.insert({'prompt': p} for p in test_prompts), expected_rows=2)
        results = t.select(t.completion).collect()

        # Verify we got text completions
        assert len(results) == 2
        for result in results:
            assert isinstance(result['completion'], str), result['completion']
            assert len(result['completion'].strip()) > 0
        assert 'Paris' in results[1]['completion']

    def test_text_classification(self, uses_db: None) -> None:
        skip_test_if_no_config('token', 'hf')
        skip_test_if_not_installed('transformers')
        from pixeltable.functions.huggingface import text_classification

        t = pxt.create_table('test_tbl', {'text': pxt.String | None})
        test_texts = ['I love this product!', 'This is terrible.']

        # Test with a sentiment analysis model
        t.add_computed_column(
            sentiment=text_classification(t.text, model_id='cardiffnlp/twitter-roberta-base-sentiment-latest', top_k=2)
        )

        validate_update_status(t.insert({'text': text} for text in test_texts), expected_rows=2)
        results = t.select(t.sentiment).collect()

        # Verify we got classification results
        assert len(results) == 2
        for result in results:
            assert isinstance(result['sentiment'], list)
            assert len(result['sentiment']) <= 2  # top_k=2
            for item in result['sentiment']:
                assert 'label' in item
                assert 'score' in item
        assert results[0]['sentiment'][0]['label_text'] == 'positive'
        assert results[1]['sentiment'][0]['label_text'] == 'negative'

        t.add_computed_column(
            sentiment_all=text_classification(
                t.text, model_id='cardiffnlp/twitter-roberta-base-sentiment-latest', top_k=5
            )
        )
        for result in t.select(t.sentiment_all).collect():
            items = result['sentiment_all']
            assert sorted(item['label_text'] for item in items) == ['negative', 'neutral', 'positive']
            scores = [item['score'] for item in items]
            assert scores == sorted(scores, reverse=True)

    def test_image_captioning(self, uses_db: None, sample_file_server: SampleFileServer) -> None:
        skip_test_if_no_config('token', 'hf')
        skip_test_if_not_installed('transformers')
        from pixeltable.functions.huggingface import image_captioning

        t = pxt.create_table('test_tbl', {'img': pxt.Image | None})

        # Test with BLIP model
        t.add_computed_column(
            caption=image_captioning(
                t.img, model_id='Salesforce/blip-image-captioning-base', model_kwargs={'max_length': 30}
            )
        )

        validate_update_status(t.insert(img=sample_file_server.url(SAMPLE_IMAGE_FILE_PATH)), expected_rows=1)
        result = t.select(t.caption).collect()[0]

        # Verify we got a caption
        assert isinstance(result['caption'], str)
        assert 'food' in result['caption']

    def test_summarization(self, uses_db: None) -> None:
        skip_test_if_no_config('token', 'hf')
        skip_test_if_not_installed('transformers')
        from pixeltable.functions.huggingface import summarization

        t = pxt.create_table('test_tbl', {'text': pxt.String | None})
        long_text = (
            'Machine learning is a method of data analysis that automates analytical model building. '
            'It is a branch of artificial intelligence based on the idea that systems can learn from data, '
            'identify patterns and make decisions with minimal human intervention.'
        )

        # Test with BART model
        t.add_computed_column(
            summary=summarization(
                t.text, model_id='Falconsai/text_summarization', model_kwargs={'max_length': 50, 'min_length': 10}
            )
        )

        validate_update_status(t.insert(text=long_text), expected_rows=1)
        result = t.select(t.summary).collect()[0]

        # Verify we got a summary
        assert isinstance(result['summary'], str)
        assert len(result['summary'].strip()) > 0
        assert len(result['summary']) < len(long_text)  # Should be shorter than original

    def test_question_answering(self, uses_db: None) -> None:
        skip_test_if_no_config('token', 'hf')
        skip_test_if_not_installed('transformers')
        from pixeltable.functions.huggingface import question_answering

        t = pxt.create_table('test_tbl', {'context': pxt.String | None, 'question': pxt.String | None})
        context = 'Paris is the capital of France.'
        question = 'What is the capital of France?'

        # Test with DistilBERT QA model
        t.add_computed_column(
            answer=question_answering(t.question, t.context, model_id='distilbert-base-cased-distilled-squad')
        )

        validate_update_status(t.insert(context=context, question=question), expected_rows=1)
        result = t.select(t.answer).collect()[0]

        # Verify we got an answer
        assert isinstance(result['answer'], dict)
        assert 'answer' in result['answer']
        assert 'score' in result['answer']
        assert 'paris' in result['answer']['answer'].lower()

    def test_translation(self, uses_db: None) -> None:
        skip_test_if_no_config('token', 'hf')
        skip_test_if_not_installed('sentencepiece', 'transformers')
        from pixeltable.functions.huggingface import translation

        t = pxt.create_table('test_tbl', {'text': pxt.String | None})
        english_text = 'Hello, how are you?'

        # Test with Helsinki-NLP translation model
        t.add_computed_column(french=translation(t.text, model_id='Helsinki-NLP/opus-mt-en-fr'))

        validate_update_status(t.insert(text=english_text), expected_rows=1)
        result = t.select(t.french).collect()[0]

        # Verify we got a translation
        assert isinstance(result['french'], str)
        assert len(result['french'].strip()) > 0
        assert result['french'] != english_text  # Should be different from input

    def test_named_entity_recognition(self, uses_db: None) -> None:
        skip_test_if_no_config('token', 'hf')
        skip_test_if_not_installed('transformers')
        from pixeltable.functions.huggingface import token_classification

        t = pxt.create_table('test_tbl', {'text': pxt.String | None})
        text_with_entities = 'Apple Inc. is located in Cupertino, California.'

        # Test with BERT NER model
        t.add_computed_column(
            entities=token_classification(t.text, model_id='dslim/bert-base-NER', aggregation_strategy='simple')
        )

        validate_update_status(t.insert(text=text_with_entities), expected_rows=1)
        result = t.select(t.entities).collect()[0]

        # Verify we got entities
        assert isinstance(result['entities'], list)
        assert len(result['entities']) > 0
        for entity in result['entities']:
            assert 'entity_group' in entity
            assert 'score' in entity
            assert 'word' in entity

    def test_automatic_speech_recognition(self, uses_db: None) -> None:
        skip_test_if_no_config('token', 'hf')
        skip_test_if_not_installed('torchcodec', 'transformers')
        from pixeltable.functions.huggingface import automatic_speech_recognition

        t = pxt.create_table('test_tbl', {'audio': pxt.Audio | None})
        audio_file = next(
            file for file in get_audio_files() if file.endswith('jfk_1961_0109_cityuponahill-excerpt.flac')
        )

        # Test with Whisper model
        t.add_computed_column(transcript=automatic_speech_recognition(t.audio, model_id='openai/whisper-tiny'))

        validate_update_status(t.insert(audio=audio_file), expected_rows=1)
        result = t.select(t.transcript).collect()[0]

        # Verify we got a transcription
        assert isinstance(result['transcript'], str)
        assert len(result['transcript'].strip()) > 0

    def test_text_to_speech(self, uses_db: None) -> None:
        skip_test_if_no_config('token', 'hf')
        skip_test_if_not_installed('transformers', 'datasets', 'soundfile')
        from pixeltable.functions.huggingface import text_to_speech

        t = pxt.create_table('test_tbl', {'text': pxt.String | None})
        test_text = 'Hello world, this is a test.'

        # Test with SpeechT5 model
        t.add_computed_column(
            audio=text_to_speech(t.text, model_id='microsoft/speecht5_tts', vocoder='microsoft/speecht5_hifigan')
        )

        validate_update_status(t.insert(text=test_text), expected_rows=1)
        result = t.select(t.audio).collect()[0]

        # Verify we got audio data
        assert result['audio'] is not None
        # Audio should be pxt.Audio type - basic check that it's not empty

    def test_text_to_image(self, uses_db: None) -> None:
        skip_test_if_no_config('token', 'hf')
        skip_test_if_not_installed('transformers')
        skip_test_if_not_installed('diffusers')
        from pixeltable.functions.huggingface import text_to_image

        t = pxt.create_table('test_tbl', {'prompt': pxt.String | None})
        test_prompt = 'a simple red circle'

        # Test with Stable Diffusion (use small image size for faster testing)
        t.add_computed_column(
            image=text_to_image(
                t.prompt,
                model_id='hf-internal-testing/tiny-sd-pipe',
                height=256,
                width=256,
                seed=42,
                model_kwargs={'num_inference_steps': 10},  # Fewer steps for testing
            )
        )

        validate_update_status(t.insert(prompt=test_prompt), expected_rows=1)
        img = t.select(t.image).collect()[0]['image']
        assert img.size == (256, 256)
        assert np.asarray(img).std() > 0

    def test_image_to_image(self, uses_db: None, sample_file_server: SampleFileServer) -> None:
        skip_test_if_no_config('token', 'hf')
        skip_test_if_not_installed('transformers')
        skip_test_if_not_installed('diffusers')
        from pixeltable.functions.huggingface import image_to_image

        t = pxt.create_table('test_tbl', {'img': pxt.Image | None, 'prompt': pxt.String | None})
        test_prompt = 'turn this into a red circle'

        # Test with Stable Diffusion
        t.add_computed_column(small_img=t.img.resize((256, 192)))
        t.add_computed_column(
            modified_image=image_to_image(
                t.small_img,
                t.prompt,
                model_id='hf-internal-testing/tiny-sd-pipe',
                model_kwargs={'strength': 0.5, 'num_inference_steps': 10},
            )
        )

        validate_update_status(
            t.insert(img=sample_file_server.url(SAMPLE_IMAGE_FILE_PATH), prompt=test_prompt), expected_rows=1
        )
        res = t.select(t.modified_image, width=t.small_img.width, height=t.small_img.height).collect()[0]
        img = res['modified_image']
        assert img.size == (res['width'], res['height'])
        assert np.asarray(img).std() > 0

    def test_image_to_video(self, uses_db: None, sample_file_server: SampleFileServer) -> None:
        skip_test_if_no_config('token', 'hf')
        skip_test_if_not_installed('transformers')
        skip_test_if_not_installed('diffusers')
        from pixeltable.functions.huggingface import image_to_video

        t = pxt.create_table('test_tbl', {'img': pxt.Image | None})

        t.add_computed_column(
            video=image_to_video(
                t.img,
                model_id='stabilityai/stable-video-diffusion-img2vid-xt',
                num_frames=2,  # Minimal frames for testing
                model_kwargs={'num_inference_steps': 5},
            )
        )

        validate_update_status(t.insert(img=sample_file_server.url(SAMPLE_IMAGE_FILE_PATH)), expected_rows=1)
        result = t.select(t.video).collect()[0]

        # Verify we got a video
        assert result['video'] is not None
