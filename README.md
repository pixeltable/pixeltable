<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/pixeltable/pixeltable/main/docs/_hero/logo-p-dark.svg">
    <img alt="Pixeltable" src="https://raw.githubusercontent.com/pixeltable/pixeltable/main/docs/_hero/logo-p-light.svg" height="170">
  </picture>
</p>

<h1 align="center">Pixeltable</h1>

<p align="center">
  <a href="https://opensource.org/licenses/Apache-2.0"><img alt="License" src="https://img.shields.io/badge/License-Apache%202.0-0530AD.svg"></a>
  <a href="https://github.com/pixeltable/pixeltable/actions/workflows/pytest.yml?query=branch%3Amain"><img alt="tests status" src="https://github.com/pixeltable/pixeltable/actions/workflows/pytest.yml/badge.svg"></a>
  <a href="https://github.com/pixeltable/pixeltable/actions/workflows/pip-install-tests.yml?query=branch%3Amain"><img alt="pip-install-tests status" src="https://github.com/pixeltable/pixeltable/actions/workflows/pip-install-tests.yml/badge.svg"></a>
  <a href="https://github.com/pixeltable/pixeltable/actions/workflows/stress-tests.yml?query=branch%3Amain"><img alt="stress-tests status" src="https://github.com/pixeltable/pixeltable/actions/workflows/stress-tests.yml/badge.svg"></a>
  <a href="https://pypi.org/project/pixeltable/"><img alt="PyPI Package" src="https://img.shields.io/pypi/v/pixeltable?color=4D148C"></a>
  <a href="https://pypi.org/project/pixeltable/"><img alt="Python" src="https://img.shields.io/pypi/pyversions/pixeltable"></a>
</p>

<div align="center">
  <a href="https://docs.pixeltable.com/">Documentation</a>
  <span>&nbsp;&nbsp;•&nbsp;&nbsp;</span>
  <a href="https://discord.gg/QPyqFYx2UN">Discord</a>
  <span>&nbsp;&nbsp;•&nbsp;&nbsp;</span>
  <a href="https://docs.pixeltable.com/platform/cli">CLI</a>
  <span>&nbsp;&nbsp;•&nbsp;&nbsp;</span>
  <a href="https://docs.pixeltable.com/cloud">Cloud</a>
</div>

<br>

Pixeltable is a database and orchestration system for AI applications. Declare your tables as Python classes, and
your model calls and media transformations as computed columns. Pixeltable computes those columns when you insert
rows, stores the results, and serves them to your application through API endpoints.

Pixeltable is open source, built by the co-creators of Apache Parquet and Apache Impala. It runs locally on its
own PostgreSQL instance, and [Pixeltable Cloud](https://docs.pixeltable.com/cloud) runs the same code as a
hosted service.

[Quickstart →](https://docs.pixeltable.com/overview/quick-start)

## What can I do with Pixeltable

**Build backends for AI apps**, each served as an API from a single source file:

- [Chat with your documents](https://docs.pixeltable.com/use-cases/multimodal-backend)
- [Agents with tools and memory](https://docs.pixeltable.com/use-cases/agentic-workflows)
- AI image and video generation
- Complex orchestration pipelines involving media files and documents
- Structured data from PDFs and scans

**Curate ML datasets**, each versioned, shareable, and ready to export for training and evals:

- Model and prompt evals with LLM judges
- Golden sets from production traces
- Synthetic fine-tuning data
- [Versioned training sets for PyTorch](https://docs.pixeltable.com/howto/cookbooks/data/data-export-pytorch)

## What is Pixeltable

<details name="lang" open>
<summary><b>Python</b></summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/readme-images/what-is-pixeltable-python-dark.svg">
  <img alt="What is Pixeltable: four numbered points, with the same numbers on the matching code in app.py and udfs.py. 1. Multi-user, transactional database management system: tables, transactions, atomicity and queries, just like Postgres (the Videos class in app.py). 2. Media and document column types: video, audio, images, documents and arrays; Pixeltable handles the files, locally or in object stores (the video column). 3. Complex orchestration logic via computed columns: model inference and media transformations are part of your data schema (the first_frame and summary columns). 4. Fully extensible with custom logic: add any transformation or API call as a user-defined function, aggregate or iterator (the summarize UDF in udfs.py, which app.py imports)." src="docs/readme-images/what-is-pixeltable-python-light.svg">
</picture>

</details>
<details name="lang">
<summary><b>TypeScript</b></summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/readme-images/what-is-pixeltable-typescript-dark.svg">
  <img alt="What is Pixeltable: four numbered points, with the same numbers on the matching code in app.ts and udfs.py. 1. Multi-user, transactional database management system: tables, transactions, atomicity and queries, just like Postgres (the Videos class in app.ts). 2. Media and document column types: video, audio, images, documents and arrays; Pixeltable handles the files, locally or in object stores (the video column). 3. Complex orchestration logic via computed columns: model inference and media transformations are part of your data schema (the first_frame and summary columns). 4. Fully extensible with custom logic: add any transformation or API call as a user-defined function, aggregate or iterator (the summarize UDF in udfs.py, which app.ts calls through pxt.fn('udfs.summarize'))." src="docs/readme-images/what-is-pixeltable-typescript-light.svg">
</picture>

</details>


## What's included

**Integrations for all popular inference providers and Hugging Face models**\
Pixeltable comes pre-packaged with integrations for [Anthropic](https://docs.pixeltable.com/sdk/latest/anthropic),
[OpenAI](https://docs.pixeltable.com/sdk/latest/openai),
[Together.ai](https://docs.pixeltable.com/sdk/latest/together), [FAL](https://docs.pixeltable.com/sdk/latest/fal),
... ([and 21 more](https://docs.pixeltable.com/integrations/frameworks)) as well as a large number of
[Hugging Face model classes](https://docs.pixeltable.com/sdk/latest/huggingface).

**Comprehensive functionality for images, videos, audio, and documents**\
Pixeltable includes integrations of the most popular Python packages for media-related functionality
([PIL](https://docs.pixeltable.com/sdk/latest/image), [ffmpeg/pyav](https://docs.pixeltable.com/sdk/latest/video),
[pyscenedetect](https://docs.pixeltable.com/howto/cookbooks/video/video-scene-detection)).

It also comes with [built-in functions](https://docs.pixeltable.com/sdk/latest/functions) to chunk documents, audio,
and video, and to extract frames and audio from video.

**AI-optimal developer experience**

- The [Pixeltable skill](https://github.com/pixeltable/pixeltable-skill) teaches coding agents such as Claude Code,
Antigravity, Codex, and Cursor to write Pixeltable apps
- Pixeltable's [type safety](https://docs.pixeltable.com/platform/type-system) provides guardrails that prevent the most common operational failures
- Low-latency [CLI](https://docs.pixeltable.com/platform/cli) for fast [agentic iteration](https://docs.pixeltable.com/overview/building-pixeltable-with-llms)
- All [UDFs/UDAs](https://docs.pixeltable.com/platform/udfs-in-pixeltable) are [discoverable via the CLI](https://docs.pixeltable.com/platform/cli#functions)

**Native Python SDK**\
Similar to SQLAlchemy and Pydantic, Pixeltable's
[class-based table declarations](https://docs.pixeltable.com/platform/cli#the-file) are compact and intuitive.
[Queries](https://docs.pixeltable.com/tutorials/queries-and-expressions) are constructed programmatically, similar
to SQLAlchemy.

**Native TypeScript SDK (experimental)**\
Pixeltable's TypeScript SDK offers the full functionality of the Python SDK, also with class-based schemas.


## Building backends for AI apps

Pixeltable lets you build backends for online applications that deal with media data and/or have
complex orchestration logic:

- **Create table structures, custom logic, and HTTP services** programmatically, in Python source files
- **Use the CLI** to create tables in your database and start and stop services, from the source files

Pixeltable syntax is very compact, and we can implement each of the sample applications in a single source file
that ties together the data schema, custom logic, and services.

### Example 1: indexing a video database

<details>
<summary><b>Steps</b></summary>

We're creating a serving system for an application that allows users to upload videos and
search them with text queries, which match both the transcript and the video frames. The steps:
- Create a table to store user videos and do audio extraction and transcription on them
- Add materialized views on top of that table for a) sentence splitting and indexing and b) frame extraction and
  indexing
- Add a service with endpoints for video file upload and search
- Use the CLI to create physical tables in the db and start the service

#### Step 1: Transcribe videos

We create a table `Videos` with computed columns for audio extraction and Whisper transcription:
- When inserting a row into the `Videos` table, you only pass in the video (as a local file path or URI).
- Pixeltable then extracts its audio, runs Whisper on the audio, and stores both results in the row.

```python
import pixeltable as pxt

# Pixeltable comes with a large library of built-in model inference and media-related functions
import pixeltable.functions as pxtf

TableModel = pxt.model_base()

class Videos(TableModel, name='videos'):
    # an auto-generated id as primary key
    id = pxt.Column(value=pxtf.uuid.uuid7(), primary_key=True)
    
    # input column
    video: pxt.Video
    
    # output columns
    audio = pxtf.video.extract_audio(video, format='mp3')
    transcript = pxtf.whisper.transcribe(audio, model='base.en')
```

#### Step 2: Index sentences and frames

We do sentence splitting of the transcript and frame extraction on the original video via materialized views (tables
that are automatically kept in sync with their base table):
- `Sentences` has one row per sentence of each transcript
- `Frames` has one row per second of video
- When inserting, updating, or deleting rows in the `Videos` table, Pixeltable automatically keeps the `Sentences`
  and `Frames` views in sync.
- This includes updating the embedding indexes created in the views, so there is no need for a separate vector db.

```python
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
```

#### Step 3: Serve uploads and search

We create a service with handlers for video uploads and text search:
- `FastAPIRouter` is a FastAPI `APIRouter` that automatically creates routes from your tables and queries. We use that
  here to create a route `/videos` to upload a user video.
- Your own FastAPI handlers can also query the tables directly. In our example, the `/search` route runs two similarity
  queries on the `Sentences` and `Frames` views and returns a combined result.


```python
from fastapi import FastAPI
from pixeltable.serving import FastAPIRouter

api = FastAPIRouter()

# POST /videos stores the upload and returns a job URL; Pixeltable computes the rest in the background
api.add_insert_route(Videos, path='/videos', uploadfile_inputs=[Videos.video], outputs=[Videos.id], background=True)

app = FastAPI()
app.include_router(api)

# GET /search?query=... returns the 5 closest sentences and the 5 closest frames
@app.get('/search')
def search_text(query: str) -> dict[str, list[dict]]:
    # we use the similarity() pseudo-function on the column Sentences.text
    s_sim = Sentences.text.similarity(string=query)
    
    # this query:
    # - finds the 5 most similar rows with .order_by(s_sim, asc=False).limit(5)
    # - returns Sentences.id, which is the 'id' column of the Videos table (the base of Sentences)
    sentences = Sentences.order_by(s_sim, asc=False).limit(5).select(Sentences.id, sim=s_sim).collect()
    
    f_sim = Frames.frame.similarity(string=query)
    frames = Frames.order_by(f_sim, asc=False).limit(5).select(Frames.id, sim=f_sim).collect()
    # CLIP scores text against text higher than text against images: a merged list would rank all sentences first
    return {'sentences': list(sentences), 'frames': list(frames)}
```

#### Step 4: Create the table structures and start the service

We use the Pixeltable CLI to create the tables and start the local service, from the single source file we just
authored (which you can find [here](https://github.com/pixeltable/pixeltable/blob/main/docs/readme-examples/video_app.py)):
- `pxt schema update` creates the physical tables/views in the database, along with the index structures.
- `pxt service update` starts the service

You need Python 3.11 or later and the `ffmpeg` command-line tool, which Whisper uses to read audio. Whisper and CLIP
run locally, so there's no API key to set. From the folder with `video_app.py`, run:

```bash
pip install -U 'pixeltable[serve]' openai-whisper transformers spacy
python -m spacy download en_core_web_sm     # string_splitter() splits sentences with this model
pxt init                                    # makes this folder a project
pxt schema update video_app.py video_app    # creates the table, the two views, and their indexes
```

Then start the service. Replace `PORT` with the printed port and `talk.mp4` with your video:

```bash
pxt service update video_app.py video_app    # starts the service and prints its URL
curl -F video=@talk.mp4 http://127.0.0.1:PORT/videos
# {"id": "...", "job_url": "http://127.0.0.1:PORT/_pxt/jobs/..."}
curl 'http://127.0.0.1:PORT/search?query=pricing'
# {"sentences": [{"id": "...", "sim": ...}, ...], "frames": [{"id": "...", "sim": ...}, ...]}
```

The upload returns before the transcription is done. Run `curl` on the `job_url` to see the job's status.

Complete source file: [video_app.py](https://github.com/pixeltable/pixeltable/blob/main/docs/readme-examples/video_app.py)

</details>

### Example 2: indexing a PDF library

<details>
<summary><b>Steps</b></summary>

We're creating a serving system for an application that allows users to upload PDFs and search them with text
queries, which match both the sentences and the page images. The steps:
- Create a table to store user documents, with views on top of it for a) sentence splitting and indexing and b) page
  rendering and indexing
- Add a service with endpoints for document upload and search
- Use the CLI to create physical tables in the db and start the service

#### Step 1: Split PDFs into sentences and pages

We create a table `Documents` and two materialized views on top of it, for sentence splitting and page rendering;
materialized views are tables that are automatically kept in sync with their base table:
- When inserting a row into the `Documents` table, you only pass in the PDF.
- `Chunks` has one row per sentence, with its page number
- `Pages` has one row per page, rendered as an image
- Pixeltable keeps both views and their embedding indexes in sync with the `Documents` table.
- `pxt.Document` columns also accept HTML, Markdown, Office, and text files. This example accepts only PDFs, because
  `document_splitter()` renders page images only for PDFs: any other format fails the insert.

```python
import pixeltable as pxt
import pixeltable.functions as pxtf

TableModel = pxt.model_base()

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
```

#### Step 2: Serve uploads and search

We create a service with handlers for PDF uploads and text search:
- `FastAPIRouter` creates the route `/documents` to upload a PDF.
- The `/search` route runs two similarity queries on the `Chunks` and `Pages` views and returns a combined result. Page
  numbers in the result start at 0.

```python
from fastapi import FastAPI
from pixeltable.serving import FastAPIRouter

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
    
    # this query:
    # - finds the 5 most similar rows with .order_by(c_sim, asc=False).limit(5)
    # - returns Chunks.id, which is the 'id' column of the Documents table (the base of Chunks)
    sentences = Chunks.order_by(c_sim, asc=False).limit(5).select(Chunks.id, Chunks.page, sim=c_sim).collect()
    
    p_sim = Pages.image.similarity(string=query)
    pages = Pages.order_by(p_sim, asc=False).limit(5).select(Pages.id, Pages.page, sim=p_sim).collect()
    # CLIP scores text against text higher than text against images: a merged list would rank all sentences first
    return {'sentences': list(sentences), 'pages': list(pages)}
```

#### Step 3: Create the table structures and start the service

We use the Pixeltable CLI to create the tables and start the local service, from the single source file with the code
above (which you can find [here](https://github.com/pixeltable/pixeltable/blob/main/docs/readme-examples/pdf_app.py)):
- `pxt schema update` creates the physical tables/views in the database, along with the index structures.
- `pxt service update` starts the service

You need Python 3.11 or later. CLIP runs locally, so there's no API key to set. From the folder with `pdf_app.py`,
run:

```bash
pip install -U 'pixeltable[serve]' torch transformers spacy
python -m spacy download en_core_web_sm     # document_splitter() splits sentences with this model
pxt init                                    # makes this folder a project
pxt schema update pdf_app.py pdf_app        # creates the table, the two views, and their indexes
```

Then start the service. Replace `PORT` with the printed port and `report.pdf` with your PDF:

```bash
pxt service update pdf_app.py pdf_app    # starts the service and prints its URL
curl -F doc=@report.pdf http://127.0.0.1:PORT/documents
# {"id": "...", "job_url": "http://127.0.0.1:PORT/_pxt/jobs/..."}
curl 'http://127.0.0.1:PORT/search?query=revenue'
# {"sentences": [{"id": "...", "page": ..., "sim": ...}, ...], "pages": [{"id": "...", "page": ..., "sim": ...}, ...]}
```

The upload returns before Pixeltable has split and indexed the PDF. Run `curl` on the `job_url` to see the job's status.

Complete source file: [pdf_app.py](https://github.com/pixeltable/pixeltable/blob/main/docs/readme-examples/pdf_app.py)

</details>

### Example 3: indexing an image collection

<details>
<summary><b>Steps</b></summary>

We're creating a serving system for an application that allows users to upload images and search them with text
queries, including queries for small details. The steps:
- Create a table to store user images, caption them, and index them
- Add a view on top of that table that splits each image into tiles and indexes them
- Add a service with endpoints for image upload and search
- Use the CLI to create physical tables in the db and start the service

#### Step 1: Caption and index images

We create a table `Images` with a computed column for BLIP captioning and an embedding index on the images:
- When inserting a row into the `Images` table, you only pass in the image.
- Pixeltable then runs the BLIP captioning model on it and stores the caption in the row.
- It also computes the embedding vector for the image and updates the index.

```python
import pixeltable as pxt
import pixeltable.functions as pxtf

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
```

#### Step 2: Index tiles

We split each image into tiles via a materialized view and index the tiles; a materialized view is a table that's
automatically kept in sync with its base table:
- `Tiles` has one row per 512x512 tile of each image, with 64 pixels of overlap between tiles.
- CLIP sees every image at 224x224 pixels, so a small object in a large photo disappears. In a tile, it stays visible.
- Pixeltable doesn't store the tiles: it crops a tile from its image when a query needs one.

```python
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
```

#### Step 3: Serve uploads and search

We create a service with handlers for image uploads and text search:
- `FastAPIRouter` creates the route `/images` to upload an image.
- The `/search` route runs two similarity queries on the `Images` table and the `Tiles` view and merges the results
  into one list.

```python
from fastapi import FastAPI
from pixeltable.serving import FastAPIRouter

api = FastAPIRouter()

# POST /images stores the upload and returns a job URL; Pixeltable computes the rest in the background
api.add_insert_route(Images, path='/images', uploadfile_inputs=[Images.image], outputs=[Images.id], background=True)

app = FastAPI()
app.include_router(api)

# GET /search?query=... merges the 5 closest images and the 5 closest tiles, most similar first
@app.get('/search')
def search_text(query: str) -> list[dict]:
    i_sim = Images.image.similarity(string=query)
    
    # this query:
    # - finds the 5 most similar rows with .order_by(i_sim, asc=False).limit(5)
    # - returns Images.id and Images.caption
    images = Images.order_by(i_sim, asc=False).limit(5).select(Images.id, Images.caption, sim=i_sim).collect()
    t_sim = Tiles.tile.similarity(string=query)
    # Tiles.caption is the 'caption' column of the 'Images' base table
    tiles = (
        Tiles.order_by(t_sim, asc=False).limit(5).select(Tiles.id, Tiles.caption, Tiles.tile_box, sim=t_sim).collect()
    )
    # both lists score text against images, so their similarities are comparable
    return sorted(list(images) + list(tiles), key=lambda row: row['sim'], reverse=True)
```

#### Step 4: Create the table structures and start the service

We use the Pixeltable CLI to create the tables and start the local service, from the single source file with the code
above (which you can find [here](https://github.com/pixeltable/pixeltable/blob/main/docs/readme-examples/image_app.py)):
- `pxt schema update` creates the physical tables/views in the database, along with the index structures.
- `pxt service update` starts the service

You need Python 3.11 or later. BLIP and CLIP run locally, so there's no API key to set. From the folder with
`image_app.py`, run:

```bash
pip install -U 'pixeltable[serve]' torch transformers
pxt init                                    # makes this folder a project
pxt schema update image_app.py image_app    # creates the table, the view, and their indexes
```

Then start the service. Replace `PORT` with the printed port and `photo.jpg` with your image:

```bash
pxt service update image_app.py image_app    # starts the service and prints its URL
curl -F image=@photo.jpg http://127.0.0.1:PORT/images
# {"id": "...", "job_url": "http://127.0.0.1:PORT/_pxt/jobs/..."}
curl 'http://127.0.0.1:PORT/search?query=bicycle'
# [{"id": "...", "caption": "...", "sim": ...}, ...]
```

The upload returns before Pixeltable has captioned the image and indexed its tiles. Run `curl` on the `job_url` to see the job's status.

Complete source file: [image_app.py](https://github.com/pixeltable/pixeltable/blob/main/docs/readme-examples/image_app.py)

</details>

[HTTP serving](https://docs.pixeltable.com/howto/deployment/serving) covers routes for insert, compute, update, delete
and query, and calls from TypeScript. For larger applications, browse
[complete apps](https://github.com/pierrebrunelle/awesome-pixeltable-apps).

## Why use Pixeltable to build backends for AI apps

**A minimal stack to own**\
Just like Postgres hides the complexity of transactional index updates and a write-ahead log from its users,
Pixeltable ties together all the data infrastructure needed to run application backends (and that you don't want to
deal with anyway): transactional
storage, structured and unstructured data, auto-scaling services, an observability and monitoring layer.

The alternative is to have your coding agent generate a large amount of glue code to connect a number of disparate
infrastructure pieces. Generating that code is easy, but making sure it actually works and maintaining it is not.


**Minimal request latency through optimal parallelism**\
The Pixeltable runtime understands your request's computational graph and all its dependencies, and is able to
orchestrate all steps in an optimal manner, with maximal overlap and pipelining.



## Curating ML datasets

Pixeltable lets you build multimodal datasets and curate them for training and evals:

- **Ingest samples** from CSV, Parquet, pandas, or Hugging Face datasets, with media referenced by URL or path
- **Preprocess in computed columns** to resize and crop images, extract video frames and audio, and chunk documents
- **Pre-label with models** such as classifiers, object detectors, segmentation and captioning models, LLMs, and VLMs
- **Curate samples** by filtering on model scores and metadata, finding near-duplicates with embedding search, and
  drawing stratified samples
- **Evaluate models** by storing predictions next to the ground truth and computing per-sample and aggregate metrics
  such as mAP
- **Freeze a training set** as a snapshot, or export it as a PyTorch dataset or to COCO, Parquet, or FiftyOne
- **Add new samples incrementally**, and computed columns update automatically


### Example 1: using a custom model to identify image samples and create a PyTorch dataset

<details>
<summary><b>Steps</b></summary>

We're scoring a collection of labeled photos with our own PyTorch model and training a classifier on the best ones.
The steps:
- Create a table that scores each photo with the model, through a user-defined function
- Use the CLI to create the table in the db
- In a script, load the photos and their labels
- In a second script, select the best photos and train a classifier on them

#### Step 1: Score photos with your own model

We create a table `Photos` for labeled photos, with a computed column that scores each photo with our own model:
- `rate_quality()` is a user-defined function (UDF) that runs your model on batches of 32 images.
- When inserting a row into the `Photos` table, you pass in the image and its label.
- Pixeltable then converts the image to RGB, resizes it to 224x224 pixels, scores it with `rate_quality()`, and stores
  the score in the row.

```python
# photos.py
import PIL.Image
import pixeltable as pxt
import torch
from pixeltable.func import Batch
from torchvision.transforms.functional import to_tensor

model = torch.load('/models/quality.pt', weights_only=False).eval()  # your own PyTorch model

@pxt.udf(batch_size=32)
def rate_quality(images: Batch[PIL.Image.Image]) -> Batch[float]:
    batch = torch.stack([to_tensor(img) for img in images])
    return model(batch).squeeze(1).tolist()

TableModel = pxt.model_base()
class Photos(TableModel, name='photos'):
    image: pxt.Image
    label: pxt.Int  # class index
    quality = rate_quality(image.convert('RGB').resize((224, 224)))
```

#### Step 2: Create the table

We use the Pixeltable CLI to create the table from `photos.py`.

You need Python 3.11 or later and your model in `/models/quality.pt`. From the folder with `photos.py`, run:

```bash
pip install -U pixeltable torch torchvision
pxt init                              # makes this folder a project
pxt schema update photos.py photos    # creates the table
```

#### Step 3: Load the photos

In a script, we load the photos and their labels from a CSV file:
- `TableModel.bind_all('photos')` connects each class in `photos.py` to its table in the `photos` directory. It creates
  no tables: `pxt schema update` did that in Step 2.
- The CSV's `image` and `label` columns fill the table's columns of the same names. By default, an unreadable image
  fails the whole insert; with `on_error='ignore'`, Pixeltable inserts the row without a score and records the error
  message.
- Each run inserts the rows of `photos.csv` again, so run this script only once.

Run this script from the folder with `photos.py`:

```python
# load_photos.py
from photos import Photos, TableModel

TableModel.bind_all('photos')
# photos.csv has the columns image (an image URL, such as an s3:// URL) and label (an integer from 0 to 9)
Photos.insert('photos.csv', source_format='csv')
```

#### Step 4: Train a classifier on the best photos

In a second script, we select the best photos and fine-tune a pretrained ResNet-18 on their labels:
- `good_images` is a query that retrieves the label and image of each photo that scored above 0.8. It converts the
  image to RGB and resizes it to 224x224, the input size of ResNet-18.
- `to_pytorch_dataset()` caches the selected rows on disk and returns a PyTorch `IterableDataset`, so the `DataLoader`
  reads them in each epoch without running the query again.

Run this script from the folder with `photos.py`:

```python
# train_classifier.py
import torch
import torchvision
from torch.utils.data import DataLoader

from photos import Photos, TableModel

NUM_CLASSES = 10

TableModel.bind_all('photos')
good_images = Photos.where(Photos.quality > 0.8).select(
    Photos.label, image=Photos.image.convert('RGB').resize((224, 224))
)
dataset = good_images.to_pytorch_dataset()

# simplified training loop example
net = torchvision.models.resnet18(weights='DEFAULT')
net.fc = torch.nn.Linear(net.fc.in_features, NUM_CLASSES)
optimizer = torch.optim.AdamW(net.parameters(), lr=1e-4)
loader = DataLoader(dataset, batch_size=64)
for epoch in range(10):
    for batch in loader:
        images, labels = batch['image'], batch['label']  # shapes (N, 3, 224, 224) and (N,), with N <= 64
        loss = torch.nn.functional.cross_entropy(net(images), labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
torch.save(net.state_dict(), 'classifier.pt')
```

After you retrain the quality model, `Photos.recompute_columns('quality')` scores every photo again, and the next run
of `train_classifier.py` trains on the new selection.

Complete source files:
[photos.py](https://github.com/pixeltable/pixeltable/blob/main/docs/readme-examples/photos.py),
[load_photos.py](https://github.com/pixeltable/pixeltable/blob/main/docs/readme-examples/load_photos.py),
[train_classifier.py](https://github.com/pixeltable/pixeltable/blob/main/docs/readme-examples/train_classifier.py)

</details>

## Why use Pixeltable to curate ML datasets

**Automatic data lineage and observability**\
Computed columns in Pixeltable record the recipe for how a piece of derived data (eg, the score of a model's output
or a particular image transformation) is created, and also where it lives.

The alternative, a bunch of scripts and pile of data files with suggestive names like 'experiment_17.json', quickly gets
out of hand.


**Easy data sharing within a team**\
A Pixeltable table comprises all structured/tabular data, all unstructured/media data, and, crucially, all of the
metadata needed to make sense of a data set. It can be shared with anyone on your team by turning it into a hosted
table in Pixeltable Cloud (available in the free tier; [sign up here](https://www.pixeltable.com/signup)).

The alternative, a gzipped archive of a CSV plus a bunch of media/text files plus a script to reassemble everything
into a working system, is messy and error-prone.


**Automatic data and schema versioning**\
Pixeltable automatically keeps track of all data changes - adding more derived data and also adding more data samples -
and lets you inspect the version history and also revert your most recent changes.



## When not to use Pixeltable

**You need a drop-in replacement for Postgres.**\
If Postgres fits your data and your application doesn't compute much of it with models, stay with Postgres or a hosted
Postgres service.

**You need an analytical database.**\
Pixeltable runs models over large datasets, but TPC-DS-style queries that scan and aggregate billions of rows belong
in a data warehouse.

**You need to control the exact path of every byte through your system.**\
Pixeltable gives you complete control over your application/domain logic, but comes with its own set of components for
storing and indexing table data and creating serving endpoints.

**You need custom UDFs with exactly-once semantics.**\
An example would be a UDF that makes a deposit to a user's bank account. This is best handled by a workflow system
such as Temporal.

If you use Pinecone, Postgres, LangGraph, or Airflow today, [Migrate to Pixeltable](https://docs.pixeltable.com/howto/coming-from) shows how
the same work looks in Pixeltable.


## FAQ

<details>
<summary>Do I have to replace my Postgres database?</summary>

No. Pixeltable runs next to your existing database, and the two aren't connected: you move data between them as
between any two databases. `pxt.io` imports SQL query results, CSV, Parquet, and other formats, and `export_sql()`,
`export_parquet()`, and `to_pytorch_dataset()` copy a table or query out.

</details>

<details>
<summary>Where is my data stored?</summary>

Locally, the first `pxt` command starts a background process with Pixeltable's own PostgreSQL. Media files go to local
disk or to [your own S3, GCS, or Azure bucket](https://docs.pixeltable.com/integrations/cloud-storage). Media columns
also accept URLs, such as `s3://` URLs: Pixeltable keeps the reference and downloads the file into a local cache when
it needs it.
[How it works](https://docs.pixeltable.com/overview/how-it-works#the-catalog)

</details>

<details>
<summary>How do I use my own Anthropic/OpenAI/... account to make inference calls?</summary>

Pixeltable calls each provider's API directly with your key, so the provider bills your account. Locally, set the
provider's environment variable, such as `OPENAI_API_KEY` or `ANTHROPIC_API_KEY`, before the first `pxt` command. Or
add `api_key = '...'` to the provider's section of `~/.pixeltable/config.toml`, such as `[openai]`. On Pixeltable
Cloud, store the key as a secret: `pxt secret set pxt://myorg OPENAI_API_KEY=sk-...`.
[Configuration](https://docs.pixeltable.com/platform/configuration) lists the variable for each provider.

</details>

<details>
<summary>How do I run it in production?</summary>

`pxt schema update app.py my_app` creates the tables in `app.py`, and `pxt service update app.py my_app` starts the
services. You can run the same app on your own servers, inside your own FastAPI app, or on Pixeltable Cloud, which
scales the services for you. [Self-hosting](https://docs.pixeltable.com/howto/deployment/overview)

</details>

<details>
<summary>What happens when a model call fails?</summary>

By default, the whole insert fails and stores nothing. With `insert(..., on_error='ignore')`, Pixeltable stores the
rows and records the error in the failed cell, and `pxt recompute --errors-only` reruns just those cells. API calls
stay within the provider's rate limits, and Pixeltable retries rate-limit errors.
[When computed columns run](https://docs.pixeltable.com/overview/how-it-works#when-computed-columns-run)

</details>


<details>
<summary>What does adding a model column cost?</summary>

Adding a model column to a table with data calls the model once for every existing row. `pxt schema diff` lists the
changes before `pxt schema update` applies them. After you change a column's definition, `pxt recompute` reruns it and
the columns that depend on it.

</details>


## Contributing

Bug reports and PRs are welcome: [CONTRIBUTING.md](https://github.com/pixeltable/pixeltable/blob/main/CONTRIBUTING.md). Questions go to [Discord](https://discord.gg/QPyqFYx2UN) or [GitHub Discussions](https://github.com/pixeltable/pixeltable/discussions). Pixeltable is Apache 2.0.
