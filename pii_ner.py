from collections import Counter
import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer, AutoModelForCausalLM,BitsAndBytesConfig
import json
import re

def extract_predictions(model, tokenizer, text):
    pred_labels = []
    inputs = tokenizer(text, return_tensors="pt", is_split_into_words=False, return_attention_mask=True)
    with torch.no_grad():
        outputs = model(**inputs)

    predictions = outputs.logits.argmax(dim=-1)[0].cpu().numpy()
    word_ids = inputs.word_ids(batch_index=0)

    # Align prediction to word level (first token of each word)
    word_preds = []
    previous_word_idx = None
    for idx, word_idx in enumerate(word_ids):
        if word_idx is None or word_idx == previous_word_idx:
            continue  # Skip special tokens and subwords
        label = model.config.id2label[predictions[idx]]
        word_preds.append(label)
        previous_word_idx = word_idx

    pred_labels.append(word_preds)
    return pred_labels


def majority_class(predictions):

    classes = [label.split("-",1)[1] if "-" in label else label for sub in predictions for label in sub]
    count = Counter(classes)

    if len(count) == len(classes):
        for cls in classes:
            if cls != "O":
                return cls
        return "O"

    return count.most_common(1)[0][0]

def map_class_label(pred):

    prediction = majority_class(pred)

    map = {
        'per': {'nome', 'cognome'},
        'code': {'codice_fiscale', 'bic', 'password'},
        'loc': {'stato', 'luogo', 'indirizzo'},
        'datetime': {'data', 'orario'}
    }

    prediction = prediction.strip().lower()

    for label, class_set in map.items():
        if prediction in class_set:
            return label.upper()

    return None

def llm_inference(model, tokenizer, text):

    message = [
        {
            "role":"system",
            "content":("You are an AI assistant that given an entity (like person names, hospital names, alphanumeric codes, dates) you assign a PII label to it. "
                    "The labels are: PER, CODE, LOC, DATETIME. If the entity is not a PII entity you return 'O'.\n"
                    "If an entity is a person name you return 'PER'.\n"
                    "If an entity is a code (like a password, a bic, or an alphanumeric) you return 'CODE'.\n"
                    "If an entity is a location (like a state, a city, a hospital name, an address) you return 'LOC'.\n"
                    "If an entity is a date or a time you return 'DATETIME'.\n"
                    "Return only ONE label, nothing else. The label must be only one, you can't give more than one answer per entity. Just one label.\n"
                   )},
        {
            "role":"user",
            "content": text
        }
    ]
    inputs = tokenizer.apply_chat_template(message, tokenize=True, return_dict=True, add_special_tokens=True,
                                           return_tensors="pt").to(model.device)

    input_ids = inputs["input_ids"]
    input_length = input_ids.shape[1]
    # Generate a response
    outputs = model.generate(
        inputs["input_ids"],
        attention_mask=inputs['attention_mask'],
        pad_token_id=tokenizer.eos_token_id,
        repetition_penalty=1,
        max_new_tokens=512,
        temperature=0.8,
        top_p=0.9,
        do_sample=True,
    )

    # Decode the output tokens to text
    out = outputs[0][input_length:]
    response = tokenizer.decode(out, skip_special_tokens=True).strip()
    response = re.sub(r'\bassistant\b', '', response)
    return response
