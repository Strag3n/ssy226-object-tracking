"""Names and metadata shared by the offline experiment writers."""

import hashlib
import json
import re
from datetime import datetime
from uuid import uuid4


MODEL_NAMES = {
    'IDEA-Research/grounding-dino-tiny': 'gdino-tiny',
    'facebook/sam2.1-hiera-base-plus': 'sam2.1-base-plus',
    'facebook/sam2.1-hiera-tiny': 'sam2.1-tiny',
    'depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf': 'da2-indoor-small',
}
STAGE_NAMES = {
    'detection': 'detect',
    'full-pipeline': 'full',
    'segmentation': 'segment',
    '3d-measurements': 'depth-3d',
    'kalman-only': 'kalman',
}


def short_model(model):
    if model is None:
        return 'unknown'
    if model in MODEL_NAMES:
        return MODEL_NAMES[model]
    name = re.sub(r'[^a-zA-Z0-9._-]+', '-', model.rsplit('/', 1)[-1]).strip('.-')
    suffix = hashlib.sha256(model.encode()).hexdigest()[:6]
    return f'{name[:10]}-{suffix}'


def new_run(root, stage, recording, *, models, label=None, settings=None, sources=None):
    tags = '__'.join(short_model(models[key]) for key in ('detector', 'segmenter', 'depth')
                    if key in models) or 'filter'
    scenario, _, take = recording.partition('/')
    take_number = take.removeprefix(scenario + '_')
    if take_number and not take_number.isdecimal():
        take_number = hashlib.sha256(take.encode()).hexdigest()[:6]
    take_tag = f'r{take_number}-' if take_number else ''
    started_at = datetime.now().astimezone()
    run_id = take_tag + started_at.strftime('%y%m%d-%H%M%S') + '-' + uuid4().hex[:8]
    # Keep paths short enough for tools with Windows's traditional path limit.
    output = root / scenario / STAGE_NAMES[stage] / tags / run_id
    output.mkdir(parents=True, exist_ok=False)
    metadata = dict(
        layout_version=1, run_id=run_id, started_at=started_at.isoformat(timespec='seconds'),
        status='running', stage=stage, recording=recording, label=label,
        models=models, settings=settings or {},
        sources={key: str(path.resolve()) for key, path in (sources or {}).items() if path is not None},
    )
    (output / 'run.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    return output


def complete_run(output):
    path = output / 'run.json'
    metadata = json.loads(path.read_text(encoding='utf-8'))
    metadata['status'] = 'complete'
    metadata['finished_at'] = datetime.now().astimezone().isoformat(timespec='seconds')
    updated = path.with_suffix('.tmp')
    updated.write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    updated.replace(path)


def describe_run(folder, root):
    """Include the optional experiment label when selecting new or legacy results."""
    for candidate in (folder, *folder.parents):
        if candidate == root.parent:
            break
        path = candidate / 'run.json'
        if path.is_file():
            return json.loads(path.read_text(encoding='utf-8'))
    return {}
