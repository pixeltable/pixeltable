import pixeltable as pxt

# Pixeltable comes with a large library of built-in model inference and media-related functions
import pixeltable.functions as pxtf
from fastapi import FastAPI
from pixeltable.serving import FastAPIRouter

TableModel = pxt.model_base()


# Step 1: Transcribe videos


class Videos(TableModel, name='videos'):
    # an auto-generated id as primary key
    id = pxt.Column(value=pxtf.uuid.uuid7(), primary_key=True)

    # input column
    video: pxt.Video

    # output columns
    audio = pxtf.video.extract_audio(video, format='mp3')
    transcript = pxtf.whisper.transcribe(audio, model='base.en')


# Step 2: Index sentences and frames

# CLIP embeds text and images in one vector space, so a text query finds frames too
clip_embed = pxtf.huggingface.clip.using(model_id='openai/clip-vit-base-patch32')


# string_splitter and frame_iterator are used to create views;
# users can also create custom iterators for complex structure transformations ("chunking")
class Sentences(
    TableModel,
    name='sentences',
    base=Videos,
    # string_splitter() adds this column:
    #   text: pxt.String
    iterator=pxtf.string.string_splitter(Videos.transcript.text, separators='sentence'),
):
    # we're adding an embedding index on the 'text' column
    __indexes__ = [pxt.EmbeddingIndex(text, embedding=clip_embed)]


class Frames(
    TableModel,
    name='frames',
    base=Videos,
    # frame_iterator() adds these columns:
    #   frame: pxt.Image
    #   frame_attrs: pxt.Json
    iterator=pxtf.video.frame_iterator(Videos.video, fps=1),
):
    # we're adding an embedding index on the 'frame' column
    __indexes__ = [pxt.EmbeddingIndex(frame, embedding=clip_embed)]


# Step 3: Serve uploads and search

api = FastAPIRouter()

# POST /videos stores the upload and returns a job URL; Pixeltable computes the rest in the background
api.add_insert_route(Videos, path='/videos', uploadfile_inputs=[Videos.video], outputs=[Videos.id], background=True)

app = FastAPI()
app.include_router(api)


# GET /search?query=... returns the 5 closest sentences and the 5 closest frames
@app.get('/search')
def search_text(query: str) -> dict[str, list[dict]]:
    s_sim = Sentences.text.similarity(string=query)
    # this query returns Sentences.id, which is the 'id' column of the Videos table (the base of Sentences)
    sentences = Sentences.order_by(s_sim, asc=False).limit(5).select(Sentences.id, sim=s_sim).collect()
    f_sim = Frames.frame.similarity(string=query)
    frames = Frames.order_by(f_sim, asc=False).limit(5).select(Frames.id, sim=f_sim).collect()
    # CLIP scores text against text higher than text against images: a merged list would rank all sentences first
    return {'sentences': list(sentences), 'frames': list(frames)}
