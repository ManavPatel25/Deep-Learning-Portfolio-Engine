"""Build the initial research findings slide deck."""

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

BACKGROUND = RGBColor(15, 23, 42)
FOREGROUND = RGBColor(226, 232, 240)
ACCENT = RGBColor(45, 212, 191)
MUTED = RGBColor(148, 163, 184)

SLIDES = [
    (
        "Can deep learning improve portfolio performance?",
        [
            "Deep Learning Portfolio Engine",
            "A reproducible comparison of forecasts and portfolio outcomes after trading costs.",
            "Research snapshot: AAPL and MSFT daily data, 2020-2024",
        ],
    ),
    (
        "Data and evaluation safeguards",
        [
            "Target: next-session close-to-close return.",
            "Chronological train, validation, and final test periods.",
            "Select models by validation net annualized Sharpe after 10 bps per traded dollar.",
            "Top-K portfolios are long-only and equal-weighted in the model tournaments.",
            "The same 2024 period has been examined repeatedly; it is no longer an independent final holdout.",
        ],
    ),
    (
        "Classical models: Gradient Boosting led validation",
        [
            "Gradient Boosting: validation net Sharpe 1.421; held-out 2024 net Sharpe 0.197.",
            "Random Forest: validation net Sharpe 0.849.",
            "Histogram Gradient Boosting: validation net Sharpe 0.375.",
            "Selected model test net return: 1.92%; maximum drawdown: -17.50%.",
        ],
    ),
    (
        "Deep models: validation strength did not guarantee test results",
        [
            "GRU led standard validation (net Sharpe 1.345), ahead of LSTM (1.038) and TCN (0.351).",
            "The selected GRU returned net Sharpe -0.273 on 2024.",
            "That loss is retained; the final test period is not used to redefine the winner.",
        ],
    ),
    (
        "Walk-forward round: GRU led the advanced candidates",
        [
            "Three expanding validation windows compared LSTM, GRU, and Transformer.",
            "GRU aggregate validation net Sharpe: 0.575; LSTM: 0.212; Transformer: 0.083.",
            "Selected GRU held-out 2024 net Sharpe: 0.296; net return: 3.66%.",
            "This validation protocol differs from the earlier round and is not directly rankable against it.",
        ],
    ),
    (
        "Portfolio construction options",
        [
            "Top-K positive signals: equal weights.",
            "Constrained mean-variance: AAPL 80%, MSFT 20% (max weight 80%).",
            "Minimum volatility: AAPL 43.64%, MSFT 56.36%.",
            "Risk parity: AAPL 49.29%, MSFT 50.71%.",
            "These allocations use pre-2024 estimates and are not held-out comparisons.",
        ],
    ),
    (
        "Conclusion and next steps",
        [
            "The workflow implements chronological comparison, transaction costs, risk metrics, and allocation methods.",
            "Only two large-cap assets were tested; execution, market impact, and survivorship limitations remain.",
            "Expand the universe, freeze the protocol, and evaluate once on a later untouched period.",
            "For research demonstration only; not investment advice.",
        ],
    ),
]


def build_presentation(output_path: Path | None = None) -> Path:
    """Create the PowerPoint summary and return its path."""
    if output_path is None:
        output_path = Path(__file__).with_name("final_presentation.pptx")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    presentation = Presentation()
    presentation.slide_width = Inches(13.333)
    presentation.slide_height = Inches(7.5)
    blank_layout = presentation.slide_layouts[6]

    for slide_number, (title, bullets) in enumerate(SLIDES, start=1):
        slide = presentation.slides.add_slide(blank_layout)
        slide.background.fill.solid()
        slide.background.fill.fore_color.rgb = BACKGROUND

        accent = slide.shapes.add_shape(
            MSO_SHAPE.RECTANGLE,
            Inches(0.65),
            Inches(0.72),
            Inches(0.12),
            Inches(0.75),
        )
        accent.fill.solid()
        accent.fill.fore_color.rgb = ACCENT
        accent.line.fill.background()

        title_box = slide.shapes.add_textbox(
            Inches(1.0), Inches(0.68), Inches(11.6), Inches(0.9)
        )
        title_frame = title_box.text_frame
        title_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
        title_paragraph = title_frame.paragraphs[0]
        title_paragraph.text = title
        title_paragraph.font.name = "Aptos Display"
        title_paragraph.font.size = Pt(28)
        title_paragraph.font.bold = True
        title_paragraph.font.color.rgb = FOREGROUND

        body_box = slide.shapes.add_textbox(
            Inches(1.0), Inches(2.0), Inches(11.3), Inches(4.5)
        )
        body_frame = body_box.text_frame
        body_frame.word_wrap = True
        body_frame.margin_left = Inches(0.05)
        body_frame.margin_right = Inches(0.05)
        for index, bullet in enumerate(bullets):
            paragraph = (
                body_frame.paragraphs[0]
                if index == 0
                else body_frame.add_paragraph()
            )
            paragraph.text = bullet
            paragraph.level = 0
            paragraph.space_after = Pt(18)
            paragraph.font.name = "Aptos"
            paragraph.font.size = Pt(19)
            paragraph.font.color.rgb = FOREGROUND

        footer = slide.shapes.add_textbox(
            Inches(1.0), Inches(7.0), Inches(11.3), Inches(0.25)
        )
        footer_paragraph = footer.text_frame.paragraphs[0]
        footer_paragraph.text = (
            f"DEEP LEARNING PORTFOLIO ENGINE     |     RESEARCH SNAPSHOT     |     {slide_number:02}"
        )
        footer_paragraph.font.name = "Aptos"
        footer_paragraph.font.size = Pt(9)
        footer_paragraph.font.color.rgb = MUTED
        footer_paragraph.alignment = PP_ALIGN.RIGHT

    presentation.save(output_path)
    return output_path


if __name__ == "__main__":
    print(build_presentation())
