# Piper voice license review

Reviewed on **2026-12-27** against the actual `MODEL_CARD` files in the
`sherpa-onnx` `tts-models` release archives used by AVSync. This is a source
review, **not legal advice** and not a blanket license grant for model weights
or generated audio.

Piper's own guidance is important: the dataset `License` line describes only
that voice's recordings, while the `Training` section can lead to another
voice and another dataset. Read the whole chain before commercial use or
redistribution. See [Voice licensing](https://github.com/OHF-Voice/piper1-gpl/blob/main/docs/LICENSING.md)
and [Commercial use](https://github.com/OHF-Voice/piper1-gpl/blob/main/docs/COMMERCIAL_USE.md).

## Current catalog entries

`restricted` means the shipped card or its documented base does not support
treating the voice as commercially cleared. `review_required` means the custom
terms still need a human review. The existing default selections are usability
choices, **not** license approvals; the UI now shows the review state next to
each voice.

| Voice | Shipped dataset license | Shipped training chain | Status |
|---|---|---|---|
| `de_DE-thorsten-medium` | CC0 | Lessac medium | restricted |
| `de_DE-kerstin-low` | CC0 | Ryan low | restricted |
| `de_DE-thorsten_emotional-medium` | CC0 | Thorsten medium → Lessac medium | restricted |
| `en_US-lessac-medium` | Blizzard 2013 license link | trained from scratch | restricted |
| `en_US-amy-medium` | See URL (MycroftAI) | Lessac medium | restricted |
| `es_ES-sharvard-medium` | CC BY 3.0 | Lessac medium | restricted; attribution also required |
| `fr_FR-tom-medium` | AGPLv3 | See URL | restricted |
| `it_IT-paola-medium` | See URL | Lessac medium | restricted |
| `it_IT-riccardo-x_low` | See URL (M-AILABS) | trained from scratch | review_required |
| `pt_BR-jeff-medium` | CC0 | Lessac medium | restricted |
| `nl_NL-ronnie-medium` | CC0 | Lessac medium | restricted |
| `ru_RU-irina-medium` | Unknown | Lessac medium | restricted |
| `zh_CN-huayan-medium` | Unknown | Lessac medium | restricted |

The archives carry the model card; AVSync does not strip it during extraction.
Keep that card with any redistributed voice pack.

## Audited public-domain alternatives

These entries were added as optional catalog voices. Their shipped cards say
public domain and trained from scratch; they are marked `public_domain` in the
UI. They are not silently made first-run defaults.

| Voice | Shipped card evidence |
|---|---|
| `en_US-ljspeech-medium` | Public domain; LJ Speech; trained from scratch |
| `en_US-kristin-medium` | Public domain; LibriVox recordings; trained from scratch |
| `en_US-norman-medium` | Public domain; LibriVox recordings; trained from scratch |
| `es_ES-carlfm-x_low` | Public domain; trained from scratch |

The Windows packaged-EXE demo and synthesis proof use `en_US-ljspeech-medium`
and `en_US-norman-medium`, so the real-speech proof no longer depends on the
restrictive Lessac/Amy path.

## Candidates rejected after reading their shipped cards

`en_US-joe-medium`, `es_ES-davefx-medium`, `fr_FR-siwis-medium`,
`pt_BR-cadu-medium`, `nl_NL-pim-medium` and `ru_RU-denis-medium` have
CC0/CC-BY dataset labels but their shipped cards name Lessac as the base.
`zh_CN-chaowen-medium` names Xiao Ya as its base. They are therefore not
presented as commercial-clearance replacements.

## Reproduce the audit

The utility downloads public archives to a temporary directory, reads only
the model cards, and deletes each archive. It does not run during application
startup and does not add model files to Git.

```bash
python scripts/audit_voice_licenses.py --output /tmp/voice-licenses.json
python scripts/audit_voice_licenses.py --compact --only en_US-ljspeech-medium
python scripts/audit_voice_licenses.py --asset vits-piper-en_US-norman-medium.tar.bz2
```

For a commercial product, have a lawyer review the specific voice version,
its complete training chain, attribution requirements and redistribution terms.
