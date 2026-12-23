# Data schema & annotation protocol

## Files
- `data/gt.json`: list of {"image_id", "class_id", "box": [x1,y1,x2,y2]}
- predictions: same + "score" in [0,1]. Boxes absolute pixels, xyxy, x2>x1, y2>y1.

## Classes (fill in yours)
| class_id | name | definition |
|---|---|---|
| 0 | TBD | TBD |

## Annotation protocol
- Tight bounding box around the visible defect extent; one box per defect instance.
- Ambiguous / borderline cases: mark and exclude from GT (list image_ids in data/excluded.txt).
- Clean images: no boxes; they count toward false-alarm measurement.
- Lighting condition recorded per image in data/meta.json: {"image_id", "lighting": "direction/intensity tag"} so results can be sliced by illumination shift.
