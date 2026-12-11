# BCI Home: controlling home devices with a mental task

A brain–computer interface (BCI) that lets a user control home devices by thought.
A wearable EEG headset (EMOTIV EPOC X, 14 sensors) streams the brain signal; an AI model
recognizes a simple mental task (silent mental arithmetic) and tells it apart from rest;
the recognized task selects options in a spoken menu: three radio stations, a lamp
(through a Wi-Fi smart relay) and an alert to a caregiver.

The model is trained for each user from that user's own recordings.

## How it works

```
EPOC X ──LSL──▶ live_bci.py ──LSL "BCI_CountP"──▶ bci_home/bci_home.py ──▶ lamp (Shelly relay)
 14 sensors     6–14 Hz filter, 3 s window,         scanning menu with voice      radio stream
                Riemannian tangent space + LDA      prompts; selects an option    Telegram alert
                outputs p(mental task)              after several decisions
```

| File | What it does |
|---|---|
| `live_train.py` | Trains a user's model from their recordings and saves `live_model_<ID>.joblib`. |
| `live_bci.py` | Reads the EEG stream, runs the model every window and publishes p(mental task) over LSL. |
| `bci_common.py` | Shared model part needed to reload a saved model. |
| `toggle_profile_example.json` | Example decoder settings. With the menu only its smoothing is used; its k-of-n rule is for the decoder's own direct lamp switch. |
| `bci_home/bci_home.py` | The menu app: Radio (3 stations) and Devices (Light, Alert, Extra). |
| `bci_home/tests/` | Test suite for the app (155 tests). |

## Requirements

- Windows 10/11, Python 3.10 (tkinter included).
- App: `pip install -r bci_home/requirements.txt` (the radio also needs an internet connection).
- Decoder and training: `pip install numpy scipy mne pyriemann scikit-learn joblib pylsl`.
- For live use: an EMOTIV EPOC X with EmotivPRO (LSL outlet on), a Shelly 1 Gen3 relay on the same local network
  and a Telegram bot for the alert. Without them, add `--no-lamp` and/or `--no-alert`.

## Quick start (no headset)

Try the menu with the keyboard: hold SPACE to stand for the mental task.

```bat
cd bci_home
python bci_home.py --source keyboard --menu --no-lamp --no-alert
```

(or double-click `run_menu_keyboard_nolamp.bat`)

## Train a model for a new user

1. Record the user's EEG with cued trials of mental task and rest (event codes 769 = task, 770 = rest),
   saved as `data_<ID>/COUNT-*.gdf` next to `live_train.py`. We recorded with OpenViBE's acquisition
   scenario adapted to the counting cue (not included here, because OpenViBE files have their own license).
2. Train: `python live_train.py --subject <ID>` → `live_model_<ID>.joblib`.
3. Copy `toggle_profile_example.json` to `toggle_profile_<ID>.json` and adjust if needed.

## Live use

Start EmotivPRO with the LSL outlet on, then:

```bat
cd bci_home
run_menu_headset.bat <ID>
```

This starts `live_bci.py` (decoder) in its own window and then the menu app. The menu selects an option
when at least 7 decisions in its 10 s window are above p = 0.70 (`lsl_K` and `lsl_threshold` in `bci_home.py`).
The app refuses to start if the lamp or the Telegram alert is not set up (see below).

### Lamp
Set `shelly_id` in `bci_home/bci_home.py` to your Shelly 1 Gen3 device id. The app finds it on the
local network (the Windows Mobile Hotspot subnet 192.168.137.x first, then the laptop's own networks) and
switches it with local HTTP commands, with no cloud account.

### Caregiver alert (Telegram)
Copy `bci_home/telegram_secret.example.json` to `bci_home/telegram_secret.json`, put your bot token
from @BotFather in it. From the caregiver's Telegram, open the bot and press Start, then run
`python bci_home.py --telegram-setup` (it saves that chat id) and `python bci_home.py --telegram-test`.
`telegram_secret.json` is listed in `.gitignore`: never commit it.

### Voice prompts
No voice files are included. The app speaks with an installed Arabic Windows voice if there is one,
otherwise it plays `bci_home/sounds/menu_1.wav` … `menu_8.wav` (see [bci_home/sounds/README.md](bci_home/sounds/README.md)),
otherwise it beeps.

## Run the tests

```bat
cd bci_home
pip install -r requirements-dev.txt
python -m pytest -q
```

## What is not in this repository

No EEG recordings, no trained models, no participant information and no voice files are included.

## Authors

Saleh H. Al-Amoudi, Mohammad A. Al-Bounny, Ammar M. Hafeedh

## License

MIT, see [LICENSE](LICENSE).
