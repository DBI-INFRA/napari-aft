"""AFT dock widget (napari / Qt): one module per section, composed by ``AFTWidget``.

* ``widget``: ``AFTWidget``, the dock widget: builds the sections, shares state, wires the
  viewer;
* sections: ``input`` (Input), ``parameters`` (Preprocessing and the AFT tab's
  parameters), ``preview`` (vector colour and live preview, AFT tab), ``scan`` (Parameter
  search tab), ``run`` (Run AFT in the AFT tab; the Results tab), ``batch`` (Batch tab);
* shared pieces: ``shared`` (what the sections share and the signals between them),
  ``form`` (layout: group boxes, tabs, aligned grid rows, combo boxes, small widgets),
  ``plots`` (the scan plot and its theme), ``tasks`` (background jobs), ``tables``,
  ``events`` (viewer connections).

All maths is in ``napari_aft.core``; output layers are made by ``napari_aft._layers``.
"""

from .widget import AFTWidget

__all__ = ["AFTWidget"]
