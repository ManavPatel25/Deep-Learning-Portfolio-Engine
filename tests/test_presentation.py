from pptx import Presentation

from reports.build_presentation import SLIDES, build_presentation


def test_presentation_builder_creates_all_research_slides(tmp_path):
    output_path = build_presentation(tmp_path / "research.pptx")

    presentation = Presentation(output_path)

    assert len(presentation.slides) == len(SLIDES)
    for slide, (title, bullets) in zip(presentation.slides, SLIDES):
        slide_text = "\n".join(
            shape.text for shape in slide.shapes if shape.has_text_frame
        )
        assert title in slide_text
        assert bullets[0] in slide_text
