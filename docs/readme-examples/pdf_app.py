import pixeltable as pxt
import pixeltable.functions as pxtf
from fastapi import FastAPI
from pixeltable.serving import FastAPIRouter

TableModel = pxt.model_base()


# Step 1: Split PDFs into sentences and pages


class Documents(TableModel, name='documents'):
    # an auto-generated id as primary key
    id = pxt.Column(value=pxtf.uuid.uuid7(), primary_key=True)

    # input column
    doc: pxt.Document


# CLIP embeds text and images in one vector space, so a text query finds pages too
clip_embed = pxtf.huggingface.clip.using(model_id='openai/clip-vit-base-patch32')


class Chunks(
    TableModel,
    name='chunks',
    base=Documents,
    # document_splitter() adds these columns:
    #   text: pxt.String
    #   page: pxt.Int | None
    # we want to split on sentences because CLIP reads only the first 77 tokens of a text
    iterator=pxtf.document.document_splitter(Documents.doc, separators='page,sentence', metadata='page'),
):
    # we're adding an embedding index on the 'text' column
    __indexes__ = [pxt.EmbeddingIndex(text, embedding=clip_embed)]


class Pages(
    TableModel,
    name='pages',
    base=Documents,
    # with elements=['image'], document_splitter() adds these columns:
    #   image: pxt.Image
    #   page: pxt.Int | None
    iterator=pxtf.document.document_splitter(Documents.doc, separators='page', elements=['image'], metadata='page'),
):
    # we're adding an embedding index on the 'image' column
    __indexes__ = [pxt.EmbeddingIndex(image, embedding=clip_embed)]


# Step 2: Serve uploads and search

api = FastAPIRouter()

# POST /documents stores the upload and returns a job URL; Pixeltable computes the rest in the background
api.add_insert_route(
    Documents, path='/documents', uploadfile_inputs=[Documents.doc], outputs=[Documents.id], background=True
)

app = FastAPI()
app.include_router(api)


# GET /search?query=... returns the 5 closest sentences and the 5 closest pages
@app.get('/search')
def search_text(query: str) -> dict[str, list[dict]]:
    c_sim = Chunks.text.similarity(string=query)
    # this query returns Chunks.id, which is the 'id' column of the Documents table (the base of Chunks)
    sentences = Chunks.order_by(c_sim, asc=False).limit(5).select(Chunks.id, Chunks.page, sim=c_sim).collect()
    p_sim = Pages.image.similarity(string=query)
    pages = Pages.order_by(p_sim, asc=False).limit(5).select(Pages.id, Pages.page, sim=p_sim).collect()
    # CLIP scores text against text higher than text against images: a merged list would rank all sentences first
    return {'sentences': list(sentences), 'pages': list(pages)}
