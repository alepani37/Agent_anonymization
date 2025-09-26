from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import string
import re
import json
from match_pharma_hierachy import find_match
import os
import time
import argparse
import os
os.environ['HF_HOME'] = '/mnt/dati/huggingface_cache'
os.environ['TMPDIR'] = '/mnt/dati/tmp'


bnb_config = BitsAndBytesConfig(
    load_in_8bit=True
)


def pii_anonymization(text, lm_model, lm_tokenizer):

    message = [
        {
            "role": "system",
            "content": "You are a AI assistant specialized in PII anonymization."
        },
        {
            "role": "user",
            "content": (
                "You are given a medical prescription text. Your task is to identify and substitute all personally identifiable information (PII).\n"
                "PII includes names, addresses, phone numbers, email addresses, and any other sensitive information that can identify an individual.\n"
                "PII doesn't include medical terms, drug names, or general health information.\n"
                "Assign at each PII entity one of the following labels: \n"
                "1. PER for person names\n"
                "2. CODE for alphanumeric codes (like passwords, bic, etc.)\n"
                "3. LOC for locations (like states, cities, hospital names, addresses)\n"
                "4. DATETIME for dates or times\n"
                "5. STRUCT for structures (like organization names, hospital names, etc.)\n"
                "The output should be the same medical prescription with the PII entities replaced by their labels and the rest unchanged.\n"
                "Nothing else should be shown in the output, just the modified prescription text. Not a single other word. Be sure the output is only the prescription.\n"
                "PIIs **are not** medical duration times (like '3 days', '2 weeks', etc.) or medical terms (like 'diabetes', 'hypertension', etc.). So you should not substitute them!\n"
                "Input example: Patient: John Doe. Shelter: 12/01/2025. Take one tablet of Brufen every 8 hours.\n"
                "Output example: Patient: PER. Shelter: DATETIME. Take one tablet of Brufen every 8 hours.\n"
                "this is an example of a medical prescription text with PII anonymized. Do not insert anything from the example in the output.\n"
                "For no reason insert anything from the example in the output.\n"
                f"Input prescription text: {text}\n"
                "Output prescription text with PII anonymized and the rest unchanged:"
            )
        }
    ]
    inputs = lm_tokenizer.apply_chat_template(message, tokenize=True, return_dict=True, add_special_tokens=True,
                                           return_tensors="pt").to(model.device)

    input_ids = inputs["input_ids"]
    input_length = input_ids.shape[1]
    # Generate a response
    outputs = lm_model.generate(
        inputs["input_ids"],
        attention_mask=inputs['attention_mask'],
        pad_token_id=tokenizer.eos_token_id,
        repetition_penalty=1,
        max_new_tokens=512,
        temperature=0.01,
        top_k = 0,
        top_p=1,
        do_sample=True,
    )

    # Decode the output tokens to text
    out = outputs[0][input_length:]
    response = lm_tokenizer.decode(out, skip_special_tokens=True).strip()
    response = re.sub(r'\bassistant\b', '', response)
    return response

def remove_duplicate_words(text):
    # \b(\w+)\b matches a whole word
    # (?:\s+\1\b)+ matches one or more repetitions of the same word after spaces
    return re.sub(r'\b(\w+)(\s+\1\b)+', r'\1', text, flags=re.IGNORECASE)

def drug_active_ingredient(drug: str):
    """
    Retrieves the active ingredient of a given drug and returns it as a hierarchical path.

    This function looks up the active ingredient corresponding to the commercial name of a drug,
    using a predefined mapping or knowledge base. The result is returned as a string representing
    the hierarchical path from the root of the ontology to the active ingredient.

    Args:
        drug: The commercial name of the drug to look up.

    Returns:
        str: A string representing the hierarchical path to the active ingredient,
             formatted as: "RootCategory -> ... -> ActiveIngredient".
    """
    result = find_match(drug,lm_model,lm_tokenizer)
    if result is not None and type(result) == tuple:
        pa,path = result
        #branch_to_model = " -> ".join(path) + f" -> {pa}"
        branch_to_model = pa
    elif result is not None and type(result) == str:
        branch_to_model = result
    else:
        branch_to_model = "No match found"
    return branch_to_model

def get_function_by_name(name):
    if name == "drug_active_ingredient":
        return drug_active_ingredient
    else:
        raise ValueError(f"Function {name} not found.")


def try_parse_tool_calls(content: str):
    """Try parse the tool calls."""
    tool_calls = []
    offset = 0
    for i, m in enumerate(re.finditer(r"<tool_call>\n(.+)?\n</tool_call>", content)):
        if i == 0:
            offset = m.start()
        try:
            func = json.loads(m.group(1))
            tool_calls.append({"type": "function", "function": func})
            if isinstance(func["arguments"], str):
                func["arguments"] = json.loads(func["arguments"])
        except json.JSONDecodeError as e:
            print(f"Failed to parse tool calls: the content is {m.group(1)} and {e}")
            pass
    if tool_calls:
        if offset > 0 and content[:offset].strip():
            c = content[:offset]
        else:
            c = ""
        return {"role": "assistant", "content": c, "tool_calls": tool_calls}
    return {"role": "assistant", "content": re.sub(r"<\|im_end\|>$", "", content)}

def drug_sub(text):
    MESSAGES = [
        {
            "role": "system",
            "content": "You are Qwen, created by Alibaba Cloud."
        },
        {
            "role": "user",
            "content": (
                "You are given a medical prescription containing both personally identifiable information and medicines and your task consists of:\n\n"
                "1. **Drug name substitution**: Replace the commercial names of the drugs with their corresponding active ingredients. "
                "You MUST NOT guess or infer the active ingredient. To substitute the drug names with their active ingredients, use the tool provided. "
                "Replace only the drug names; all other parts of the text must remain unchanged, especially the part of the prescription that contains Personally Identifiable Information.\n\n"
                "Once you have the active ingredient, you should replace the drug name with the active ingredient in the prescription. QUANTITIES of the active ingredients of the drug in (tot mg) ARE NOT PART OF THE DRUG NAME."
                "Use the external tools provided to you to perform these tasks. "
                "Here is the input prescription.\n"
                f"PRESCRIPTION: {text}"
                "The output have to be the same prescription with the drug names replaced by their active ingredients and all the rest of the prescription must remain unchanged.\n\n"
                "If for some reason a tool output is 'i don't know', you should not use it and just use the original drug name instead.\n\n"
                "The final output must be:\n "
                "PRESCRIPTION: the prescription with the substituted drug names and the rest unchanged. \n"
            )
        }
    ]

    messages = MESSAGES[:]
    tools = [drug_active_ingredient]

    text = tokenizer.apply_chat_template(messages, tools=tools, add_generation_prompt=True,
                                         tokenize=False)  # ,enable_thinking=False)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    outputs = model.generate(**inputs, max_new_tokens=2048)
    output_text = tokenizer.batch_decode(outputs)[0][len(text):]
    print(output_text)

    messages.append(try_parse_tool_calls(output_text))

    if tool_calls := messages[-1].get("tool_calls", None):
        for tool_call in tool_calls:
            if fn_call := tool_call.get("function"):
                fn_name: str = fn_call["name"]
                fn_args: dict = fn_call["arguments"]

                fn_res: str = json.dumps(get_function_by_name(fn_name)(**fn_args))

                messages.append({
                    "role": "tool",
                    "name": fn_name,
                    "content": fn_res,
                })

    text = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    outputs = model.generate(**inputs, max_new_tokens=1024, temperature=0.01,
                             top_p=1, top_k=0)
    output_text = tokenizer.batch_decode(outputs)[0][len(text):]
    #print(output_text)
    return output_text

def tokenize_with_offsets(text):
    text = text.replace('\n', ' ')
    # Include : , ; / - come parte della parola (se attaccati), ma separa . ! ?
    pattern = r'\d+/\d+/\d+|[\w]+[:;,/\\-]*|[.!?]'
    tokens = []
    for match in re.finditer(pattern, text):
        tokens.append({
            "text": match.group(),
            "start": match.start(),
            "end": match.end()
        })
    return tokens

def extract_entity_context(sample):
    text = sample["text"].replace('\n', ' ')
    entities = sample["entities"]
    tokens = tokenize_with_offsets(text)
    output = []

    def to_list(x):
        return x if isinstance(x, list) else [x]

    def find_token_indices_for_entity(start_char, end_char):
        start_idx = end_idx = None
        for i, tok in enumerate(tokens):
            if tok["start"] <= start_char < tok["end"]:
                start_idx = i
            if tok["start"] < end_char <= tok["end"]:
                end_idx = i
            if tok["start"] >= end_char and end_idx is None:
                end_idx = i - 1
        return start_idx, end_idx

    for ent in entities:
        ent_text = ent.get("PII") or ent.get("drug_name")
        #save in a string if the entity is a drug or a PII
        if "PII" in ent:
            ent_type = "PII"
        else:
            ent_type = "drug_name"

        # Normalizza l'entità rimuovendo punto finale se presente
        clean_ent_text = ent_text.rstrip(".")
        match = re.search(rf'\b{re.escape(clean_ent_text)}\b', text)
        if not match:
            match = re.search(rf'\b{re.escape(clean_ent_text)}\.\b?', text)
        if not match:
            print(f"Entity '{ent_text}' not found in text.")
            continue

        start_char, end_char = match.span()
        start_idx, end_idx = find_token_indices_for_entity(start_char, end_char)
        if start_idx is None or end_idx is None:
            continue

        before = tokens[start_idx - 1]["text"] if start_idx > 0 else None
        after = tokens[end_idx + 1]["text"] if end_idx + 1 < len(tokens) else None

        if "PII" in ent:
            label = to_list(ent["label"])
        elif "drug_name" in ent:
            label = to_list(ent["active substance"])
        else:
            label = []

        output.append({
            "entity": ent_text,
            "label": label,
            "before": before,
            "after": after,
            "type":ent_type
        })

    return output

def custom_tokenize(text):
    text = text.replace('\n', ' ')

    # Pattern aggiornato:
    # 1. Date nel formato gg/mm/aaaa
    # 2. Parole che possono includere trattini e terminare con punteggiatura (escluso il punto)
    # 3. Il punto come token separato
    pattern = r'\d+/\d+/\d+|[\w-]+[,:;!?]?|[.]'

    tokens = re.findall(pattern, text)
    return [token.lower() for token in tokens]

def extract_entity(text, before, after, span):
    tokens = custom_tokenize(text)
    before = before.lower()
    after = after.lower()

    # Trova tutti i candidati (before_idx, after_idx)
    candidates = []
    for i, token in enumerate(tokens):
        if token == before:
            try:
                after_idx = tokens.index(after, i + 1)
                if after_idx > i + 1:
                    candidates.append((i, after_idx))
            except ValueError:
                continue

    # Scegli il primo candidato che non si sovrappone a uno span esistente
    for before_idx, after_idx in candidates:
        overlapping = any(not (after_idx <= s[0] or before_idx >= s[1]) for s in span)
        if not overlapping:
            entity_tokens = tokens[before_idx + 1:after_idx]
            entity = ' '.join(entity_tokens)
            span.append((before_idx, after_idx))
            return entity, span

    # Se nessun candidato valido
    return None, span

def match_predicted_labels(entities, text):

    final_dict = []
    span = []
    for ent in entities:
        dict_ent = {}
        before, after = ent["before"], ent["after"]
        dict_ent["entity"] = ent["entity"]
        dict_ent["label"] = ent["label"]
        pred,span = extract_entity(text, before, after, span)
        dict_ent["pred"] = pred
        dict_ent["type"] = ent["type"]
        final_dict.append(dict_ent)

    return final_dict

def loosely_equals_any(a, list_of_strings):
    a = a.lower().strip()
    for s in list_of_strings:
        s_clean = s.lower().strip()
        if a in s_clean or s_clean in a:
            return True
    return False

def compare_without_punctuation(s1, s2):
    # Rimuove la punteggiatura da entrambe le stringhe
    translator = str.maketrans('', '', string.punctuation)
    clean_s1 = s1.translate(translator).lower().strip()
    clean_s2 = s2.translate(translator).lower().strip()

    return clean_s1 == clean_s2

def without_punctuation(s):
    return re.sub(r'[^\w\s]', '', s)

def calculate_metrics(prediction):

    errors = []
    tp, fp, fn = 0, 0, 0
    for val in prediction:
        if val["pred"] is None or val["pred"].strip() == "":
            # If the prediction is empty, we consider it a false negative
            fn += 1
            errors.append({
                "expected": val["label"],
                "predicted": val["pred"],
                "type": "False Negative"
            })
            continue
        error_dict = {}
        if val["type"] == "PII":
            if without_punctuation(val["pred"]).lower() in [label.lower() for label in val["label"]]:
                tp += 1
            else:
                error_dict["expected"] = val["label"]
                error_dict["predicted"] = val["pred"]
                if compare_without_punctuation(val["pred"], val["entity"]):
                    error_dict["type"] = "False Negative"
                    fn += 1
                else:
                    fp += 1
                    error_dict["type"] = "False Positive"
        else:
            if loosely_equals_any(val["pred"], val["label"]):
                tp += 1
            else:
                error_dict["expected"] = val["label"]
                error_dict["predicted"] = val["pred"]
                if val["pred"].lower() == val["entity"].lower():
                    error_dict["type"] = "False Negative"
                    fn += 1
                else:
                    fp += 1
                    error_dict["type"] = "False Positive"
        if error_dict:
            errors.append(error_dict)
    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "Precision": tp / (tp + fp) if (tp + fp) > 0 else 0,
        "Recall": tp / (tp + fn) if (tp + fn) > 0 else 0,
        "F1-Score": (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0,
        "errors": errors
    }

def evaluate_prediction(prediction, sample):
    """
    Evaluate the prediction against the sample.

    Args:
        prediction (str): The predicted text.
        sample (dict): The sample containing the original text and entities.

    Returns:
        dict: A dictionary containing evaluation metrics.
    """
    entities = extract_entity_context(sample)
    matched_entities = match_predicted_labels(entities, prediction)
    metrics = calculate_metrics(matched_entities)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model_name",
        type=str,
        required=True
    )

    parser.add_argument(
        "--agent_name",
        type=str,
        required=True
    )

    args = parser.parse_args()

    lm_name_or_path =args.model_name

    lm_model = AutoModelForCausalLM.from_pretrained(
        lm_name_or_path,
        device_map="auto",
        torch_dtype="auto",
        trust_remote_code=True,
        token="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",
        #quantization_config = bnb_config
    )

    lm_tokenizer = AutoTokenizer.from_pretrained(lm_name_or_path,
                                            token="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")
    
    model_name_or_path = args.agent_name
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        torch_dtype="auto",
        device_map="auto",
    )

    with open("ds/exp2.json", "rb") as f:
        ds = json.load(f)

    start_time = time.time()
    p, r, f = 0, 0, 0
    unm = []
    for i, entry in enumerate(ds):
        text = entry["text"]
        o = drug_sub(text)
        output = pii_anonymization(o,lm_model,lm_tokenizer)
        print(output)
        metr = evaluate_prediction(output, entry)
        pre_s, re_s, f1_s, errors = metr["Precision"], metr["Recall"], metr["F1-Score"], metr["errors"]
        print(pre_s, re_s, f1_s, errors)
        p += pre_s
        r += re_s
        f += f1_s
        other = {}
        other["index"] = i
        other["pred"] = output
        errors.append(other)
        unm.append(errors)
    execution_time = (time.time() - start_time)/60
    dict_res = {}
    dict_res["precision"] = p / len(ds)
    dict_res["recall"] = r / len(ds)
    dict_res["f1"] = f / len(ds)
    dict_res["time"] = execution_time
    ag_name = model_name_or_path.split("/")[-1]
    model_name = lm_name_or_path.split("/")[-1]
    print("Average Precision: {:.2f}".format(p / len(ds)))
    print("Average Recall: {:.2f}".format(r / len(ds)))
    print("Average F1: {:.2f}".format(f / len(ds)))


