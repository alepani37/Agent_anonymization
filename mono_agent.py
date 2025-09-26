#%%
from transformers import AutoModelForCausalLM, AutoTokenizer,AutoModelForTokenClassification, BitsAndBytesConfig
from match_pharma_hierachy import find_match
import json
import re
from pii_ner import extract_predictions,map_class_label,llm_inference
import string
import argparse
import time
import os
os.environ['HF_HOME'] = '/mnt/dati/huggingface_cache'
os.environ['TMPDIR'] = '/mnt/dati/tmp'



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
    result = find_match(drug,model_ll,tokenizer_ll)
    if result is not None and type(result) == tuple:
        pa,path = result
        #branch_to_model = " -> ".join(path) + f" -> {pa}"
        branch_to_model = pa
    elif result is not None and type(result) == str:
        branch_to_model = result
    else:
        branch_to_model = "No match found"
    return branch_to_model


def identify_pii(entity: str):
    """
    Identifies the named entity category of a given text span using a pre-trained NER model.

    This function applies a named entity recognition (NER) pipeline to the input text and returns
    the predicted entity group (e.g., "DRUG", "PERSON", "ORG") associated with the given string.
    Entities are grouped when overlapping or contiguous tokens refer to the same concept.

    Args:
        entity: The text span to analyze, typically a word or short phrase.

    Returns:
        str: The predicted entity group label assigned to the input text.
    """

    pred = extract_predictions(model_pii,tokenizer_pii,entity)
    res = map_class_label(pred)
    if res is not None:
        return res
    else:
        return llm_inference(model_ll,tokenizer_ll,entity)


def get_function_by_name(name):
    if name == "drug_active_ingredient":
        return drug_active_ingredient
    elif name == "identify_pii":
        return identify_pii
    else:
        raise ValueError(f"Function {name} not found.")


def try_parse_tool_calls(content: str):
    """Try parse the tool calls."""
    tool_calls = []
    offset = 0
    for i, m in enumerate(re.finditer(r"<tool_call>\n(.+)?\n</tool_call>", str(content))):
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

def sub(prescription: str):
    MESSAGES = [
        {
            "role": "system",
            "content": "You are Qwen, created by Alibaba Cloud."
        },
        {
            "role": "user",
           "content": (
                "You are given a medical prescription and your task consists of two steps:\n\n"
                "1. **Drug name substitution**:\n"
                "- Replace all drug commercial names in the prescription with their corresponding active ingredients.\n"
                "- You MUST use the Drug Name Substitution Tool output to do this.\n"
                "- Do NOT guess or infer active ingredients. If the tool does not return a substitution for a drug name, leave it unchanged.\n"
                "- Replace only the drug names; all other parts of the text must remain unchanged.\n"
                "- QUANTITIES (e.g., mg) ARE NOT PART OF THE DRUG NAME and must not be altered.\n\n"
                "2. **PII substitution**:\n"
                "- Replace ONLY and ALL the actual personally identifiable information (PII) found in the prescription with the corresponding LABELS provided by the PII Tool.\n"
                "- Be sure to look the following list of PII entities:\n"
                "- PII includes: **personal names, surnames, patient IDs,tax codes (which are uppercases alphanumeric codes), alphanumeric codes, hospital names, clinics, shelters, addresses, dates, and locations** in both **Italian and English**.\n"
                "- When you identify a PII entity, be sure to consider it completely. Like (Mike Ross is a full entity, not just Mike or Ross).\n"
                "- DO NOT replace generic words like “name”, “surname”, “hospital”,“shelter”, etc. They are NOT PII so do not pass these terms to the pii tool.\n"
                "- DO NOT treat drug names or active ingredients as PII. Drug names must not be passed to the PII tool.\n"
                "- You have to identify all the PII entities in the prescription, no exception. The number of PII entities in a single prescription range from one to five. Bu sure to identify them all.\n"
                "**VERY IMPORTANT RULES:\n"
                "- Use **only** the provided tool. Do not guess or infer anything.\n"
                "- Replace exactly and only what the tools indicate: no more, no less.\n\n"
                "- The structure, format, and wording of the original prescription must be preserved..\n\n"
                "- The final output must contain:\n"
                "- Commercial drug names replaced with active ingredients (as per Drug Name Substitution Tool).\n"
                "- PII entities replaced with labels (as per PII Tool).\n"
                "- No trace of the original drug names or PII must remain.\n"
                "- All non-PII and non-drug content must remain exactly as in the original.\n\n"
                f"PRESCRIPTION:\n---\n{prescription}\n---\n"
            )
        }
    ]

    messages = MESSAGES[:]
    tools = [drug_active_ingredient, identify_pii]

    text = tokenizer.apply_chat_template(messages, tools=tools, add_generation_prompt=True,
                                         tokenize=False)  # ,enable_thinking=False)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    outputs = model.generate(**inputs, max_new_tokens=16384)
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
                    "arguments": fn_args,
                    "content": fn_res,
                })

    messages.append({
        "role": "user",
        "content": (
            "Now perform the substitutions in the following prescription text using the information provided by the tools.\n"
            f"Use the input prescription to perform the substitutions: {prescription}\n"
            "IMPORTANT RULES:\n"
            "- You are NOT supposed to call or use any tool in this phase.\n"
            "- You MUST replace every commercial drug name with its corresponding active ingredient exactly as provided by the Drug Name Substitution Tool.\n"
            "- You MUST replace every PII entity with the corresponding label exactly as provided by the PII Tool.\n"
            "- DO NOT leave any original drug names or PII entities in the prescription.\n"
            "- If no substitutions were provided by a tool, that category must remain unchanged.\n"
            "- Be sure to apply **all** the substitutions **correctly and completely**. If a substitution was listed in the tool output, it must appear in the prescription, no exception.\n"
            "- To be sure where to apply the substitutions, you can refer to the original prescription text and the 'content' and the 'arguments' of each tool role. In this way you can have access to the original value and the substitution value .\n"
            "- Do not use the label of a pii entity to replace a drug entity and viceversa. Each entity must be replace with the correct label, which can be found in each tool role.\n"
            "- Drug quantities and all other medical or contextual information must be preserved and untouched.\n"
            "- The original sentence structure must remain as close as possible to the input.\n"
            "- If some tool output is 'I don't know' or empty, it means that no substitution is available for that entity, so you must leave it unchanged in the output prescription.\n"
            "- not a single word,suffix, comma, dot or anything other than a substitution entity that is present in the original prescription must be missing from the final output prescription.\n"
            "The output prescription must therefore:\n"
            "- Be identical to the original prescription in structure and content\n"
            "- But with all drug names and PII entities correctly replaced according to the tool role outputs.\n"
            "- Each entity must be replaced exactly as specified in the tool outputs. No more than that. Be sure to include the rest of the prescription.\n" 
            "Example:\n"
            "Input: Patient: Mike Ross. Doctor: Emma Stone. Take one tablet of aspirin daily.\n"
            "Tool output: 'Mike Ross' -> 'PER', 'aspirin' -> 'acetylsalicylic acid'\n"
            "Output: Patient: PER. Doctor: Emma Stone. Take one tablet of acetylsalicylic acid daily.\n"
            "As you can see, the output is identical to the input in structure and content (words, spaces, punctuation), but with all drug names and PII entities replaced according to the tool role outputs.\n"
            "That was just an example, so do not use it as a prescription, use only the tool outputs ('arguments' and 'content' to have clear where to substitute and what to replace it with)and the original prescription.\n"
            "PRESCRIPTION:"
        )
    })
    text = tokenizer.apply_chat_template(messages,tools = tools, add_generation_prompt=True, tokenize=False)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    outputs = model.generate(**inputs, max_new_tokens=2048, temperature=0.01 ,
                             top_p=1, top_k=0)
    output_text = tokenizer.batch_decode(outputs)[0][len(text):]
    return output_text

def correct_prediction_by_entity_context(prediction_text, context_info):
    corrected_text = prediction_text
    visited_spans = set()
    tokens = tokenize_with_offsets(corrected_text)

    for ent in context_info:
        labels = ent.get("label", [])
        if not labels:
            continue

        before = ent.get("before", "").strip()
        after = ent.get("after", "").strip()

        match_idx = None
        label_used = None

        # Trova la prima label presente nel testo che non sia già usata
        for candidate_label in labels:
            label = candidate_label.lower()
            for i, tok in enumerate(tokens):
                if tok["text"].strip(".,:;!?").lower() == label:
                    span = (i - 1, i + 1)
                    if span not in visited_spans:
                        match_idx = i
                        label_used = label
                        break
            if match_idx is not None:
                break

        if match_idx is None:
            continue

        needs_correction = False
        insert_before = None
        insert_after = None

        # --- Check BEFORE ---
        if before:
            before_clean = before.strip(".,:;!?").lower()
            already_before = (
                match_idx > 0 and before_clean in tokens[match_idx - 1]["text"].lower()
            ) or (
                corrected_text[max(0, tokens[match_idx]["start"] - len(before) - 5):tokens[match_idx]["start"]].lower().find(before_clean) != -1
            )
            if not already_before:
                needs_correction = True
                insert_before = before + " "

        # --- Check AFTER ---
        if after:
            after_clean = after.strip(".,:;!?").lower()
            already_after = False

            next_token = tokens[match_idx + 1]["text"].lower() if match_idx < len(tokens) - 1 else ""
            next_char = corrected_text[tokens[match_idx]["end"]:tokens[match_idx]["end"] + 1]

            if after_clean == ".":
                if next_token == "." or next_char == ".":
                    already_after = True
            else:
                if next_token.strip(".,:;!?") == after_clean:
                    already_after = True

            if not already_after:
                needs_correction = True
                insert_after = after if after == "." else " " + after

        if not needs_correction:
            visited_spans.add((match_idx - 1, match_idx + 1))
            continue

        # Inserisci BEFORE se necessario
        if insert_before:
            insert_pos = tokens[match_idx]["start"]
            corrected_text = corrected_text[:insert_pos] + insert_before + corrected_text[insert_pos:]

        # Ricalcola i token dopo modifica
        tokens = tokenize_with_offsets(corrected_text)

        # Ricalcola match_idx per label usata
        match_idx = None
        for i, tok in enumerate(tokens):
            if tok["text"].strip(".,:;!?").lower() == label_used:
                span = (i - 1, i + 1)
                if span not in visited_spans:
                    match_idx = i
                    break
        if match_idx is None:
            continue

        # Inserisci AFTER se necessario
        if insert_after:
            insert_pos = tokens[match_idx]["end"]
            corrected_text = corrected_text[:insert_pos] + insert_after + corrected_text[insert_pos:]

        # Aggiorna tokens e span visitati
        tokens = tokenize_with_offsets(corrected_text)
        visited_spans.add((match_idx - 1, match_idx + 1))

    return corrected_text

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
            if val["pred"].lower() in [label.lower() for label in val["label"]]:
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
        type = str,
        required=True
    )

    args = parser.parse_args()

    ll_model_name = args.model_name
    agent_name = args.agent_name

    model_pii = AutoModelForTokenClassification.from_pretrained("DeepMount00/Italian_NER_XXL_v2")
    tokenizer_pii = AutoTokenizer.from_pretrained("DeepMount00/Italian_NER_XXL_v2")

    bnb_config = BitsAndBytesConfig(
        load_in_8bit=True
    )
    model_ll = AutoModelForCausalLM.from_pretrained(
        ll_model_name,
        device_map="auto",
        torch_dtype="auto",
        trust_remote_code=True,
        token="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",
    )
    tokenizer_ll = AutoTokenizer.from_pretrained(ll_model_name,
                                            token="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")


    model_name_or_path = agent_name
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        torch_dtype="auto",
        device_map="auto",
    )

    with open(r"ds/exp2.json", "rb") as f:
        ds = json.load(f)

    start_time = time.time()
    p,r,f = 0,0,0
    unm = []
    for i, entry in enumerate(ds):
        prescription = entry["text"]
        out = sub(prescription)
        out = out.lower()
        o = out.split("prescription:")[-1].strip()
        o = o.split("</think>")[-1].strip()
        o = correct_prediction_by_entity_context(o, extract_entity_context(entry))
        print(o)
        metr = evaluate_prediction(o, entry)
        pre_s,re_s,f1_s,errors = metr["Precision"], metr["Recall"], metr["F1-Score"], metr["errors"]
        print(pre_s,re_s,f1_s,errors)
        p += pre_s
        r += re_s
        f += f1_s
        other = {}
        other["index"] = i
        other["pred"] = o
        errors.append(other)
        unm.append(errors)
    
    execution_time = (time.time() - start_time)/60
    dict_res = {}
    dict_res["precision"] = p / len(ds)
    dict_res["recall"] = r / len(ds)
    dict_res["f1"] = f / len(ds)
    dict_res["time"] = execution_time
    model_name = ll_model_name.split("/")[-1]
    ag_name = agent_name.split("/")[-1]
    print("Average Precision: {:.2f}".format(p / len(ds)))
    print("Average Recall: {:.2f}".format(r / len(ds)))
    print("Average F1: {:.2f}".format(f / len(ds)))


