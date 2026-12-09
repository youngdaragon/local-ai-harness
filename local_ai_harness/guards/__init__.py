"""Rule-first guards that use a local model only for what rules leave.

A guard never relies on a model verdict to allow an action. Redaction fails
closed: if the model cannot run, the text does not leave. Screening and flagging
only mark items for a person to review; permissions and the tool gate block.
"""
