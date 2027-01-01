"""Bracket each physical page in an in-memory copy without rasterizing it."""
from io import BytesIO
from secrets import token_hex

from pypdf import PdfReader, PdfWriter
from pypdf.generic import ArrayObject, DecodedStreamObject, DictionaryObject, NameObject, RectangleObject


def mark_pdf(data: bytes):
    reader = PdfReader(BytesIO(data))
    writer = PdfWriter()
    markers = []
    margin = 24
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Courier"),
    })
    for number, source in enumerate(reader.pages, 1):
        if source.rotation:
            source.transfer_rotation_to_content()
        box = source.cropbox
        width, height = float(box.width), float(box.height)
        if width <= 0 or height <= 0:
            raise ValueError("Invalid PDF page dimensions")
        page = writer.add_page(source)
        left, bottom = float(box.left), float(box.bottom)
        page.mediabox = RectangleObject([left, bottom - margin, box.right, float(box.top) + margin])
        page.cropbox = page.mediabox
        # Keep shared resource dictionaries on other pages unchanged.
        resources = DictionaryObject(page.get("/Resources", DictionaryObject()).get_object())
        page[NameObject("/Resources")] = resources
        fonts = DictionaryObject(resources.get("/Font", DictionaryObject()).get_object())
        resources[NameObject("/Font")] = fonts
        key = NameObject("/MoRAMarker")
        while key in fonts:
            key = NameObject(key + "X")
        fonts[key] = font

        def label(kind, y):
            tag = f"[MORA_PAGE_{number:04d}_{kind}_{token_hex(2).upper()}]"
            size = min(13, width / (len(tag) * 0.65))
            x = left + (width - len(tag) * size * 0.6) / 2
            stream = DecodedStreamObject()
            stream.set_data(
                f"q BT {key} {size:.5f} Tf {x:.4f} {y:.4f} Td ({tag}) Tj ET Q\n".encode("ascii")
            )
            return tag, stream

        start, head = label("START", float(box.top) + 8)
        end, tail = label("END", bottom - margin + 8)
        # Clip to the old visible area and isolate the body's graphics state.
        head.set_data(head.get_data() + (
            f"q {left:.6f} {bottom:.6f} {width:.6f} {height:.6f} re W n\n"
        ).encode("ascii"))
        tail.set_data(b"\nQ\n" + tail.get_data())
        body = page.get_contents()
        streams = [head]
        if body is not None:
            streams.append(body)
        streams.append(tail)
        page.replace_contents(ArrayObject(streams))
        page.compress_content_streams()
        markers.append((start, end))
    output = BytesIO()
    writer.write(output)
    return output.getvalue(), markers
