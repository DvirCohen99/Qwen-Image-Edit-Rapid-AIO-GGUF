"""Use the tested native portrait crop for unambiguous photographic edits."""
import re

from PIL import Image

from common.imgcodec import b64_to_pil, output_size, pil_to_b64
from common.skin_match import visible_skin

_FACE_TONE = r"(?:the (?:person['’]s |subject['’]s |model['’]s )?|his |her )?face"
_DIRECTION = r"(?:lift|soften|reduce|brighten|lighten|balance|adjust|correct)"
_FACE_COMMAND = r"(?:lift|brighten|lighten|darken|relight|soften|adjust)"
_STRENGTH = r"(?: slightly| a little| a bit)?"
# Validate the whole instruction. Compound instructions with a different target
# must keep the normal full-frame path.
_PRESERVE = (
    r"(?:, keeping the original light direction, skin texture, expression and color"
    r"|, (?:keeping|preserving) (?:the )?(?:original )?(?:skin texture|identity|expression)"
    r"| without changing (?:the )?(?:expression|skin texture|identity))?"
)
_FACE_REQUEST = re.compile(
    rf"(?:please )?(?:{_FACE_COMMAND} {_FACE_TONE}{_STRENGTH}"
    rf"|{_DIRECTION} (?:the )?(?:shadows|lighting|exposure) (?:on|in|of) {_FACE_TONE}{_STRENGTH}"
    rf"|(?:make|keep) (?:the )?(?:facial skin|skin on {_FACE_TONE}) (?:look )?(?:more )?natural){_PRESERVE}"
)
_SCENE_REQUEST = re.compile(
    rf"(?:please )?(?:{_DIRECTION} (?:the )?(?:shadows|lighting|exposure) "
    rf"(?:across|in|of) (?:the |this )?(?:entire |whole )?(?:photo|photograph|image|scene){_STRENGTH}"
    rf"|(?:brighten|lighten|relight) (?:the |this )?(?:entire |whole )?(?:photo|photograph|image|scene){_STRENGTH}){_PRESERVE}"
)
_FACE_HEBREW = re.compile(
    r"(?:אפשר |בבקשה )?(?:(?:ת?בהיר|ת?חשיך|ת?איר|האר|ת?רכך|רכך) (?:קצת |מעט )?(?:את )?"
    r"(?:עור )?הפנים(?: (?:קצת|מעט|שלו|שלה))?"
    r"|(?:ת?בהיר|ת?רכך|רכך|האר|ת?איר|ת?אזן|אזן|ת?תקן|תקן) (?:קצת |מעט )?(?:את )?"
    r"(?:הצללים|התאורה|החשיפה) (?:בפנים|על הפנים|של הפנים)(?: (?:קצת|מעט))?"
    r"|(?:תן|תיתן) לעור הפנים מרקם (?:עור )?טבעי)"
    r"(?:,? (?:ושמור|ושמרי|שמור|שמרי) על (?:מרקם העור|הבעת הפנים|כיוון התאורה))?"
)
_SCENE_HEBREW = re.compile(
    r"(?:אפשר |בבקשה )?(?:(?:ת?בהיר|ת?איר|האר|ת?חשיך) (?:קצת |מעט )?(?:את )?"
    r"(?:כל )?(?:התמונה|הצילום)(?: (?:מעט|קצת))?"
    r"|(?:ת?בהיר|ת?תקן|תקן|ת?אזן|אזן|ת?רכך|רכך) (?:קצת |מעט )?(?:את )?"
    r"(?:התאורה|הצללים|החשיפה) (?:בכל התמונה|בכל הצילום|בתמונה|בצילום)(?: (?:מעט|קצת))?)"
)

_BODY_REQUEST = re.compile(
    r"(?:please )?(?:make|keep) (?:all )?(?:the )?(?:visible )?"
    r"(?:skin|body skin|skin texture)(?: (?:across|on|of) (?:the )?(?:body|whole body|entire body|arms|hands|legs))?"
    r" (?:look )?(?:more )?(?:natural|photorealistic|realistic)"
    r"(?:,? (?:while )?(?:keeping|preserving) (?:the )?(?:original )?(?:clothing|pose))?"
)
_BODY_HEBREW = re.compile(
    r"(?:בבקשה )?(?:תן|תיתן|תעשה|עשה) (?:ל)?(?:את )?(?:ש)?(?:כל )?"
    r"(?:מרקם )?(?:ה)?עור(?: (?:בכל הגוף|בגוף|בידיים|בזרועות|ברגליים))? "
    r"(?:ש?יי?ראה |להיראות |שיהיה |מרקם |מראה )?(?:יותר )?(?:טבעי|מציאותי|ריאליסטי)"
    r"(?:,? (?:ושמור|שמור|בלי לשנות) (?:על |את )?(?:הבגדים|הלבוש|התנוחה))?"
)
SCENE_PHOTO_GUIDANCE = (
    "\nApply the requested edit at its original scope throughout the full frame. Preserve existing people, "
    "clothing coverage, pose and framing. Keep already visible skin on the face, arms, hands and legs "
    "photographic, with irregular fine detail at the camera scale, subtle local tone variation, "
    "and highlights and shadows consistent with anatomy and requested light."
)


def automatic_scope(payload):
    if (payload.get("garment_mask") or payload.get("selection")
            or payload.get("quality_profile", "preview") != "preview" or len(payload["images"]) != 1):
        return None
    prompt = " ".join(payload["prompt"].casefold().split()).rstrip(".! ")
    if _FACE_REQUEST.fullmatch(prompt) or _FACE_HEBREW.fullmatch(prompt):
        return "portrait"
    if any(pattern.fullmatch(prompt) for pattern in (_SCENE_REQUEST, _SCENE_HEBREW, _BODY_REQUEST, _BODY_HEBREW)):
        return "scene"
    return None


def configure_automatic_photo(payload, scope, *, segment=visible_skin):
    """Set the renderer parameters without changing the saved user instruction."""
    if not scope:
        return payload
    original = b64_to_pil(payload["images"][0])
    if scope == "scene":
        if not segment(original, require_clothing=True).getbbox():
            return payload
        return {**payload, "automatic_photo_scope": "scene"}

    face = single_face_mask(segment(original, face_only=True))
    if face is None:
        return payload
    return {
        **payload, "mask_target": "portrait", "garment_mask": pil_to_b64(face),
        "quality_profile": "precision", "automatic_photo_scope": "portrait",
    }


def single_face_mask(detected):
    face = detected.resize((256, 256), Image.Resampling.NEAREST)
    side = 256
    pending = {i for i, value in enumerate(face.tobytes()) if value == 255}
    components = []
    while pending:
        start = pending.pop()
        component = [start]
        for pixel in component:
            x, y = pixel % side, pixel // side
            for neighbor in (
                pixel - 1 if x else -1,
                pixel + 1 if x + 1 < side else -1,
                pixel - side if y else -1,
                pixel + side if y + 1 < side else -1,
            ):
                if neighbor in pending:
                    pending.remove(neighbor)
                    component.append(neighbor)
        if len(component) >= 24:
            components.append(component)
    components.sort(key=len, reverse=True)
    if not components:
        return None
    biggest = components[0]
    if len(components) > 1 and len(components[1]) >= .18 * len(biggest):
        return None
    mask = bytearray(side * side)
    for index in biggest:
        mask[index] = 255
    return Image.frombytes("L", (side, side), bytes(mask))


def portrait_in_standard_frame(original, edited, mask):
    """Publish an automatic edit at the same size as an ordinary edit."""
    size = output_size(original.size)
    resample = Image.Resampling.LANCZOS
    baseline = original.resize(size, resample)
    adjusted = edited.resize(size, resample)
    selected = mask.resize(size, Image.Resampling.NEAREST)
    return Image.composite(adjusted, baseline, selected)
