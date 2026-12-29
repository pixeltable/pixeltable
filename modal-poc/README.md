# Modal UDF demo

Each UDF under `[tool.pixeltable.udf]` in `pyproject.toml` runs on its own Modal Server, with the CPU, memory and GPU
given there. The tables are in the local database; only the calls to those UDFs leave the machine. `app.py` defines:

- `demo/videos`: uploaded videos, with a 2-second excerpt (`clip()`).
- `demo/frames`: one frame per second of each video, captioned (`image_captioning()`), with detected objects
  (`detr_for_object_detection()`), drawn locally (`bboxes_draw()`), and a CLIP embedding index (`clip()`).
- The `demo` service: an insert route, `/videos`, and the query routes `/frames`, `/similar` and `/with-excerpt`.
  `/with-excerpt` appends a video's excerpt to the video with `concat_videos()`.

TODO: remove the /modal-poc folder once Pixeltable Cloud deploys the UDF servers.

## Deploy

You need [uv](https://docs.astral.sh/uv/) and a Modal account. Run all commands in this directory, in one shell.

```bash
uv sync --python 3.12
source .venv/bin/activate
modal token new                 # once per machine
python deploy_modal_servers.py  # deploys the Modal App pxt-udf-modal-poc
source .modal_env.sh            # the servers' URLs and credentials
```

With a Pixeltable Cloud environment that deploys UDF servers, `pxt login` and `pxt db update` replace the last three
commands.

## Run

```bash
export PIXELTABLE_HOME=~/.pixeltable-modal-poc  # the demo's own database, apart from ~/.pixeltable
export PXT_PORT=22189                           # the demo's own pxt daemon, apart from the default one
pxt schema update app.py demo
pxt service update app.py demo -f
pxt service list                                # shows the service's URL
URL=http://127.0.0.1:<port>
```

Insert a video, then query the tables:

```bash
curl -F video_id=1 -F video=@../tests/data/videos/bangkok_half_res.mp4 $URL/videos
curl -H 'Content-Type: application/json' -d '{"video_id": 1}' $URL/frames
curl -H 'Content-Type: application/json' -d '{"text": "a busy street"}' $URL/similar
curl -H 'Content-Type: application/json' -d '{"video_id": 1}' $URL/with-excerpt
```

The first insert takes about a minute: it starts the containers and loads the models. A server stops a container that
was idle for 60 seconds.

The service logs one line per call to a UDF server:

```bash
grep -h 'Modal call of' $PIXELTABLE_HOME/logs/*.log
```

After a change to `[tool.pixeltable.udf]`, deploy again and restart the service. It gets the servers' URLs and
credentials from the daemon that starts it, so stop both:

```bash
python deploy_modal_servers.py
source .modal_env.sh
pxt service stop demo
pxt daemon stop
pxt service update app.py demo -f
```

`python smoke.py` runs some of the UDFs on their servers in a table of its own and checks the results.

## Stop

```bash
pxt service stop demo
pxt daemon stop
modal app stop pxt-udf-modal-poc
```
