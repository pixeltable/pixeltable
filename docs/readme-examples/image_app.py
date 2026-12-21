import pixeltable as pxt
import pixeltable.functions as pxtf
from fastapi import FastAPI
from pixeltable.serving import FastAPIRouter

# Step 1: Caption and index images

# CLIP embeds text and images in one vector space, so a text query finds images
clip_embed = pxtf.huggingface.clip.using(model_id='openai/clip-vit-base-patch32')

TableModel = pxt.model_base()


class Images(TableModel, name='images'):
    # an auto-generated id as primary key
    id = pxt.Column(value=pxtf.uuid.uuid7(), primary_key=True)

    # input column
    image: pxt.Image

    # output column
    caption = pxtf.huggingface.image_captioning(image, model_id='Salesforce/blip-image-captioning-base')

    # we're adding an embedding index on the 'image' column
    __indexes__ = [pxt.EmbeddingIndex(image, embedding=clip_embed)]


# Step 2: Index tiles


class Tiles(
    TableModel,
    name='tiles',
    base=Images,
    # tile_iterator() adds these columns:
    #   tile: pxt.Image
    #   tile_coord: pxt.Json
    #   tile_box: pxt.Json
    iterator=pxtf.image.tile_iterator(Images.image, tile_size=(512, 512), overlap=(64, 64)),
):
    # we're adding an embedding index on the 'tile' column
    __indexes__ = [pxt.EmbeddingIndex(tile, embedding=clip_embed)]


# Step 3: Serve uploads and search

api = FastAPIRouter()

# POST /images stores the upload and returns a job URL; Pixeltable computes the rest in the background
api.add_insert_route(Images, path='/images', uploadfile_inputs=[Images.image], outputs=[Images.id], background=True)

app = FastAPI()
app.include_router(api)


# GET /search?query=... merges the 5 closest images and the 5 closest tiles, most similar first
@app.get('/search')
def search_text(query: str) -> list[dict]:
    i_sim = Images.image.similarity(string=query)
    images = Images.order_by(i_sim, asc=False).limit(5).select(Images.id, Images.caption, sim=i_sim).collect()
    t_sim = Tiles.tile.similarity(string=query)
    # Tiles.caption is the 'caption' column of the 'Images' base table
    tiles = (
        Tiles.order_by(t_sim, asc=False).limit(5).select(Tiles.id, Tiles.caption, Tiles.tile_box, sim=t_sim).collect()
    )
    # both lists score text against images, so their similarities are comparable
    return sorted(list(images) + list(tiles), key=lambda row: row['sim'], reverse=True)
