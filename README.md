# Medical intent chatbot

Live demo: https://huggingface.co/spaces/elsayedelmandoh/medical-intent-chatbot — a placeholder page for now; nothing runs there yet.


A small medical Q&A chatbot. Your sentence goes in as a bag of words, a three-layer PyTorch network picks the intent, and the bot answers from that intent's reply list. It runs in the terminal or in a Streamlit page.

Repository: https://github.com/elsayedelmandoh/medical-intent-chatbot

Built for the Innovating AI Solutions hackathon run by lablab MENA in August 2023 — see [Hackathon](#hackathon) below.

## Figure

![The bot end to end: sentence, bag of words, three-layer classifier, intent, reply, with the 0.75 confidence gate.](docs/figures/fig-sela.png)

The bot end to end: sentence, bag of words, three-layer classifier, intent, reply, with the 0.75 confidence gate.

## A real run

[![The bot answering in the Streamlit page](docs/media/demo-poster.png)](docs/media/demo-20s.mp4)

[Watch the 27-second recording](docs/media/demo-20s.mp4). Screen capture of the Streamlit page with the committed weights, no narration and no editing: five questions taken from the patterns in `intents.json`, each answered from the intent the classifier picked. The poster frame above is the fourth question and its answer, "Where do I find treatment?" to "You can find treatment by doctors or pharmacies".

## What it does

`intents.json` holds 19 tags: three conversational ones (`greeting`, `goodbye`, `thanks`) and 16 medical ones (`medical_info_1` … `medical_info_16`), each with the patterns that trigger it and the replies it can give. The bot classifies the sentence into one of those tags and returns a reply from that tag's list. If the top score is below 0.75 it answers "I do not understand…" instead of guessing.

It is a closed-domain bot: it only answers inside the intents in `intents.json`. It does not generate text and it does not look anything up. The medical replies are general information, not medical advice.

## How it works

1. `nltk_utils.py` tokenises a sentence, Porter-stems each word and builds the bag-of-words vector the model expects.
2. `model.py` is the classifier: `Linear → ReLU → Linear → ReLU → Linear`, no softmax at the end (the training loss does that).
3. `train.py` reads `intents.json`, builds the training pairs from the patterns, trains for 3000 epochs and saves the checkpoint to `chatbot_qa.pth` together with `input_size`, `hidden_size`, `output_size`, `all_words` and `tags`.
4. `chat.py` and `main.py` load that checkpoint and answer; the reply comes from whichever tag scores highest.

## Files

| file | what it is |
|---|---|
| `intents.json` | tags, patterns and replies |
| `nltk_utils.py` | tokenise, stem, bag of words |
| `model.py` | the three-layer network |
| `train.py` | trains and writes `chatbot_qa.pth` |
| `chatbot_qa.pth` | the trained checkpoint |
| `chat.py` | terminal chat, bot name "Four" |
| `main.py` | Streamlit page, "Chatbot Service" |

## Run it

```bash
pip install torch nltk numpy streamlit

python train.py           # rewrites chatbot_qa.pth from intents.json
python chat.py            # terminal chat
streamlit run main.py     # the web page
```

There is no `requirements.txt` in the repo; the line above is the set the imports need. `nltk` also needs the `punkt` tokenizer data once: `python -c "import nltk; nltk.download('punkt')"`.

## Limits

- The vocabulary and the tags come from `intents.json`, so the bot answers only inside those intents.
- Training is a separate step: change the intents and run `train.py` again, or the checkpoint stays on the old set.
- Each `medical_info_*` intent has exactly one pattern, so the model has very little to learn from and phrasing that differs from that one sentence is likely to fall under 0.75 and get "I do not understand…".

## Hackathon

Built for Innovating AI Solutions (هاكاثون تعزيز الذكاء الاصطناعي), a 48-hour online hackathon run by lablab MENA from 10 to 12 August 2023: 1,245 participants, 111 teams, 32 apps submitted. Our team, Technical care, built Sela, a smart e-health patient-relations site whose bot sorts patient complaints and inquiries and routes them to the right department. This repository is the medical Q&A bot from that work: 19 intents, one reply list each, and a 0.75 confidence gate before it answers.

## Author

Elsayed Elmandoh — NLP/LLM engineer — [elsayedelmandoh.github.io](https://elsayedelmandoh.github.io/)
