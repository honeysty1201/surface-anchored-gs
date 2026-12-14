"""Names for SAM L2 masks from a vision-language model (Azure OpenAI, Responses API).

Every call shows 4 random training views of the scene as Set-of-Mark images (each L2 mask outlined and numbered) and
asks for a name per mark. The model never sees the evaluation prompts and is never asked whether two marks are the same
object: the 3D nodes combine the names over the views (retrieval.py).

  python -m segmentation.naming <scene> ...   -> outputs/<scene>/names/call<k>.json
Environment: AZURE_OPENAI_ENDPOINT (https://<resource>.services.ai.azure.com/openai/v1), AZURE_OPENAI_API_KEY.
"""
import base64
from concurrent.futures import ThreadPoolExecutor
import json
import os
import sys
import time

import cv2
import numpy as np
from openai import OpenAI

from segmentation import paths

DEPLOYMENT = 'gpt-5.5'
CALLS = {'lerf_ovs': 10, '3dovs': 7}
VIEWS_PER_CALL = 4
MIN_PIXELS = 400
MAX_MARKS = 40  # per view, the largest masks
PROMPT = """You are given {n} photos of one real scene, taken from different viewpoints. In each photo some regions are outlined in colour and labelled with an ID: the letter is the photo (A = first photo, B = second, ...), the number is the region.

For EVERY ID listed below, say what that outlined region shows. The outline colours are only markers; report the real colour of the object. Use all photos for context (they show the same scene), but describe each region by its own content.

Fields per region:
- category: 1-2 bare nouns, no colour, no adjectives (e.g. mug, sheep, cookie, bag, table).
- name: 3-6 words that tell this item apart from similar items in the scene: [colour] [object name] with [its most distinctive visible feature: an accessory, a held item, a pattern, a shape or a material], e.g. red mug with white stripes, black bag with gold zipper, glass jar with metal lid. Add a brand or printed text only if it is readable; no character names. Use the simplest common noun.
- kind: object = a whole item; part = a part of a larger item (e.g. a leg of a chair, a label on a bag); background = wall, floor, table top, ceiling or other large structural surface; unclear = several unrelated things merged, too small or too blurry to name.

When unsure between object and part, decide by whether the outline covers the whole item. When the region is unrecognisable, use kind unclear and your best guess for the name.

IDs: {ids}"""
SCHEMA = {'type': 'object', 'additionalProperties': False, 'required': ['regions'], 'properties': {'regions': {
    'type': 'array', 'items': {'type': 'object', 'additionalProperties': False,
                               'required': ['id', 'category', 'name', 'kind'],
                               'properties': {'id': {'type': 'string'}, 'category': {'type': 'string'},
                                              'name': {'type': 'string'},
                                              'kind': {'type': 'string', 'enum': ['object', 'part', 'background', 'unclear']}}}}}}


def marked_image(scene, view, letter):
    """The view with its masks outlined and labelled <letter><number>, and label -> (view, SAM mask)."""
    sam = paths.sam_map(scene, view, 2)
    image = cv2.imread(str(next((paths.data(scene) / 'images').glob(f'{view}.*'))))
    image = cv2.resize(image, sam.shape[::-1])
    ids, counts = np.unique(sam[sam >= 0], return_counts=True)
    order = [i for i in np.argsort(-counts) if counts[i] >= MIN_PIXELS][:MAX_MARKS]
    marks, labels = {}, []
    for n, i in enumerate(order, start=1):
        mask = (sam == ids[i]).astype(np.uint8)
        colour = [(37 * n + 53) % 200 + 55, (17 * n + 149) % 200 + 55, (29 * n + 83) % 200 + 55]
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(image, contours, -1, colour, 2)
        inside = cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2, 3)[1:-1, 1:-1]
        y, x = np.unravel_index(inside.argmax(), inside.shape)
        labels.append((f'{letter}{n}', int(x), int(y)))
        marks[f'{letter}{n}'] = dict(frame=view, sam_id=int(ids[i]))
    for label, x, y in labels:  # labels last, so no outline crosses them
        (w, h), b = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, .5, 1)
        x, y = min(max(x - w // 2, 0), image.shape[1] - w - 1), min(max(y + h // 2, h + 1), image.shape[0] - b - 1)
        cv2.rectangle(image, (x - 2, y - h - 2), (x + w + 2, y + b + 1), (0, 0, 0), -1)
        cv2.putText(image, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1, cv2.LINE_AA)
    return image, marks


def name_scene(scene, seed=0):
    views = sorted(paths.split(scene)['train'])
    calls = CALLS[scene.split('/')[0]]
    pick = np.random.default_rng(seed).choice(len(views), calls * VIEWS_PER_CALL, replace=False)
    folder = paths.out(scene) / 'names'
    folder.mkdir(parents=True, exist_ok=True)
    client = OpenAI(base_url=os.environ['AZURE_OPENAI_ENDPOINT'], api_key=os.environ['AZURE_OPENAI_API_KEY'])

    def call(k):
        content, marks = [], {}
        chosen = [views[i] for i in sorted(pick[k * VIEWS_PER_CALL:(k + 1) * VIEWS_PER_CALL])]
        for letter, view in zip('ABCD', chosen):
            image, m = marked_image(scene, view, letter)
            marks.update(m)
            data = base64.b64encode(cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 90])[1]).decode()
            content.append({'type': 'input_image', 'image_url': f'data:image/jpeg;base64,{data}', 'detail': 'high'})
        content.insert(0, {'type': 'input_text', 'text': PROMPT.format(n=len(chosen), ids=', '.join(marks))})
        response = client.responses.create(
            model=DEPLOYMENT, input=[{'role': 'user', 'content': content}], reasoning={'effort': 'low'},
            text={'format': {'type': 'json_schema', 'name': 'regions', 'strict': True, 'schema': SCHEMA}})
        record = dict(views=chosen, marks=marks, regions=json.loads(response.output_text)['regions'],
                      usage=response.usage.model_dump())
        (folder / f'call{k}.json').write_text(json.dumps(record, indent=1) + '\n')

    start = time.time()
    with ThreadPoolExecutor(calls) as pool:
        list(pool.map(call, range(calls)))
    print(scene, f'{calls} calls in {time.time() - start:.1f} s', flush=True)


def load_names(scene):
    """view -> {SAM mask: name}; empty if the scene has not been named."""
    names = {}
    for path in sorted((paths.out(scene) / 'names').glob('call*.json')):
        record = json.loads(path.read_text())
        for region in record['regions']:
            mark = record['marks'][region['id']]
            names.setdefault(mark['frame'], {})[mark['sam_id']] = region['name'].strip().lower()
    return names


if __name__ == '__main__':
    for name in sys.argv[1:]:
        name_scene(name)
