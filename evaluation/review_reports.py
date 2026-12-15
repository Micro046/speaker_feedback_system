"""Render the current visual quality gate over saved outputs without new model calls."""
import json
import sys
from pathlib import Path
from speaker_feedback.reporting.combined_recommendations import (
    _merge_visual_slide_data, _visual_summary, build_combined_pdf,
)


def render(folder):
    def read(key):
        return json.loads((folder/(key+'.json')).read_text())
    payload=read('visual-payload')
    allowed={str(s['slide_id']) for s in _merge_visual_slide_data(payload)}
    original=read('visual-report')['slides']
    safe=[s for s in original if str(s['slide_id']) in allowed]
    reviewed={'summary':_visual_summary(payload),'slides':safe}
    path=build_combined_pdf(read('content-report'),reviewed,folder/'reviewed.pdf')
    print(path, len(original),len(safe))


if __name__=='__main__':
    for name in sys.argv[1:]:
        render(Path('data/outputs/optimized')/name)
