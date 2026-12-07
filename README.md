# lablab_chatbot_hc

A small intent-classification chatbot. The sentence goes in as a bag of words, a three-layer PyTorch network picks the intent, and the bot answers from that intent's reply list. It runs in the terminal or in a Streamlit page.

## How it works
1. `intents.json` lists the tags the bot knows (greeting, goodbye, thanks, medical_info_1 and the rest), the patterns that trigger each tag and the replies it can give.
2. `nltk_utils.py` tokenises a sentence, Porter-stems each word and builds the bag-of-words vector the model expects.
3. `model.py` is the classifier: three linear layers with ReLU between them and no softmax at the end.
4. `train.py` reads `intents.json`, builds the training pairs from the patterns, and saves the checkpoint to `chatbot_qa.pth` together with `input_size`, `hidden_size`, `output_size`, `all_words` and `tags`.
5. `chat.py` and `main.py` load that checkpoint and answer; the reply comes from whichever tag scores highest.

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

There is no `requirements.txt` in the repo; the line above is the set the imports need.

## Limits
- The vocabulary and the tags come from `intents.json`, so the bot answers only inside those intents.
- Training is a separate step: change the intents and run `train.py` again, or the checkpoint stays on the old set.

## Author

Elsayed Elmandoh - NLP/LLM Engineer - [elsayedelmandoh.github.io](https://elsayedelmandoh.github.io/)
