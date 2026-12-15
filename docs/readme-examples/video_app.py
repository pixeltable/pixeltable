import pixeltable as pxt
from fastapi import FastAPI

# Pixeltable comes with a large library of built-in model inference and media-related functions
from pixeltable.functions import whisper
from pixeltable.functions.huggingface import clip

# string_splitter and frame_iterator are used to create views;
# users can also create custom iterators for complex structure transformations ("chunking")
from pixeltable.functions.string import string_splitter
from pixeltable.functions.uuid import uuid7
from pixeltable.functions.video import extract_audio, frame_iterator
from pixeltable.serving import FastAPIRouter

TableModel = pxt.model_base()


# Step 1: Transcribe videos


class Videos(TableModel, name='videos'):
    # an auto-generated id as primary key
    id = pxt.Column(value=uuid7(), primary_key=True)

    # input column
    video: pxt.Video

    # output columns
    audio = extract_audio(video, format='mp3')
    transcript = whisper.transcribe(audio, model='base.en')


# Step 2: Index sentences and frames

# CLIP embeds text and images in one vector space, so a text query finds frames too
clip_embed = clip.using(model_id='openai/clip-vit-base-patch32')


class Sentences(
    TableModel,
    name='sentences',
    base=Videos,
    # string_splitter() adds a column named Sentences.text
    iterator=string_splitter(Videos.transcript.text, separators='sentence'),
):
    # we're adding an embedding index on the 'text' column
    __indexes__ = [pxt.EmbeddingIndex(text, embedding=clip_embed)]


# frame_iterator() adds columns Frames.frame and Frames.frame_attrs
class Frames(TableModel, name='frames', base=Videos, iterator=frame_iterator(Videos.video, fps=1)):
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
