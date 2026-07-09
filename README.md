# Princess Vision Alert Demo

A small proof-of-concept app for a cruise disembarkation workflow.

## What it does

- Upload an image containing a visible colored tag.
- Detects the likely tag color.
- Checks rules for meeting location and expected gangway.
- Shows an alert if the tag is at the wrong location.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Demo colors

Blue, Red, Yellow, Green, Orange, Purple.

## Notes

This demo does not use facial recognition or identify guests. It only detects visible tag color and applies business rules.