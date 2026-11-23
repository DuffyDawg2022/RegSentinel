"""
sebi_offline.py
===============
Keeps the run phase off the network (design doc section 6.5).

WHAT IT DOES
  Importing this module, before any model library is loaded, sets:
    ANONYMIZED_TELEMETRY=False   Chroma's anonymous usage reports
    HF_HUB_OFFLINE=1             no checking Hugging Face for model updates
    TRANSFORMERS_OFFLINE=1       the same, for the transformers library
    HF_HUB_DISABLE_TELEMETRY=1   Hugging Face's own usage reports

  Before this, every start printed "You are sending unauthenticated requests
  to the HF Hub": loading the reranker contacted huggingface.co each time.
  No document text was sent, but "nothing leaves the machine" has to be true
  of the network, not just of the documents.

  It works because the models and the index are already on disk. The library
  imports in this project are lazy, so the settings are in place before
  Chroma or the model libraries read them.

TWO OVERRIDES
  REGSENTINEL_ALLOW_NETWORK=1   Skip the Hugging Face offline settings. Needed
                                once, on a new machine, so the models can
                                download. Chroma's usage reports stay off.
  REGSENTINEL_NO_GUARD=1        Change nothing. Only for sebi_offline_check.py
                                --raw, to show what the libraries do by default.

PROVING IT
    python sebi_offline_check.py
"""
import os


def apply():
    if os.environ.get("REGSENTINEL_NO_GUARD") == "1":
        return "off"
    os.environ["ANONYMIZED_TELEMETRY"] = "False"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    if os.environ.get("REGSENTINEL_ALLOW_NETWORK") == "1":
        return "usage reports off, model downloads allowed"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    return "fully offline"


STATE = apply()
