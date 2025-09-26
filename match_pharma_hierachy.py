import json
from difflib import get_close_matches
import re
from transformers import AutoModelForCausalLM, AutoTokenizer,AutoModelForTokenClassification,pipeline,BitsAndBytesConfig
import pubchempy as pcp
import time, random

def safe_get_synonyms_by_cid(cid, max_retries=5, base_delay=0.5):
    """Ritorna una lista di sinonimi (può essere vuota). Tollerante ai timeout 504."""
    delay = base_delay
    for attempt in range(1, max_retries + 1):
        try:
            syns = pcp.get_synonyms(cid, namespace='cid')
            if syns and isinstance(syns, list):
                first = syns[0]
                if isinstance(first, dict) and first.get('Synonym'):
                    return first['Synonym']
            return []
        except (pcp.TimeoutError, pcp.PubChemHTTPError) as e:
            if 'Timeout' in str(e) or '504' in str(e):
                time.sleep(delay + random.random() * 0.3)
                delay *= 2
                continue
            return []
        except Exception:
            return []
    return []

results = []

results = []

with open(r"ds_reduction/farmaci_final2.json", "rb") as f:
    pharma = json.load(f)

with open(r"ds_reduction/gerarchia_principi_attivi.json", "rb") as f:
    gerarchia = json.load(f)


def normalize(text):
    text = text.lower()
    text = re.sub(r"\b(dihydrate|monohydrate|hydrochloride|sodium|potassium|base|salt|anhydrous|tablet|capsule|trihydrate|nitrate|maleate|fumarate|acetate|chloride|tartrate)\b", "", text)
    text = re.sub(r"[^a-z0-9\s]", "", text)  # rimuovi punteggiatura
    text = re.sub(r"\s+", " ", text).strip()
    return text

def normalize_pa(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)  # rimuovi punteggiatura
    text = re.sub(r"\s+", " ", text).strip()
    return text

def find_best_match(query, candidates):
    norm_query = normalize(query)
    # Aggiungiamo anche il principio attivo nella tupla
    norm_candidates = [
        (c["nome_farmaco"], normalize(c["nome_farmaco"]), c["principio_attivo"][0]) for c in candidates
    ]


    # 1. Match esatto
    for nome_farmaco, norm_nome, principio_attivo in norm_candidates:
        if norm_nome == norm_query:
            return nome_farmaco, principio_attivo

    # 2. Match parziale (contenuto)
    for nome_farmaco, norm_nome, principio_attivo in norm_candidates:
        if norm_query in norm_nome:
            return nome_farmaco, principio_attivo

    '''
    # 3. Fuzzy matching
    fuzzy = get_close_matches(norm_query, [norm_nome for _, norm_nome, _ in norm_candidates], n=1, cutoff=0.85)
    if fuzzy:
        for nome_farmaco, norm_nome, principio_attivo in norm_candidates:
            if norm_nome == fuzzy[0]:
                return nome_farmaco, principio_attivo
                '''

    return None, None

def estrai_gerachia_termini(nodo, path_corrente):
    if 'label' in nodo:
        label = nodo['label']
        percorso = path_corrente + [label]
        results.append({
            "term": label,
            "path": percorso,
        })

    if 'principi_attivi' in nodo:
        for p in nodo['principi_attivi']:
            nome = p['name']
            results.append({
                "term": nome,
                "path": path_corrente + [nodo.get('label', 'unknown')],
            })

    for figlio in nodo.get('children', []):
        estrai_gerachia_termini(figlio, path_corrente + [nodo.get('label', 'unknown')])


def find_best_match_hierachy(query, candidates):
    norm_query = normalize_pa(query)
    norm_candidates = [(c["term"], normalize_pa(c["term"]), c["path"]) for c in candidates]
    # 1. Match esatto
    for c, norm_c, path in norm_candidates:
        if norm_c == norm_query:
            return c, path

    # 2. Match parziale: query contenuta nel candidato
    for c, norm_c, path in norm_candidates:
        if norm_query in norm_c:
            return c, path

    # 3. Match parziale inverso: candidato contenuto nella query
    for c, norm_c, path in norm_candidates:
        if norm_c in norm_query:

            return c, path

    return None

def clean_assistant_prefix(text):
    return re.sub(r"^<\|?assistant\|?>\s*|^assistant:\s*|^assistant\s*", "", text, flags=re.IGNORECASE).strip()

def find_pa_llm(model,tokenizer,drug):
    message = [
        {
            "role": "system",
            "content": "You are a medical AI assistant. Your task to tell the name of the active ingredient of a drug. Use your knowledge and reasoning to provide the most accurate answer. If you don't know the answer, say 'I don't know'. Your response should be limited to the name of the active ingredient. Do not include any other information in your response.Just the name of the active ingredient!"
        },
        {
            "role": "user",
            "content": f"What is the active ingredient of the drug '{drug}'? Do not include any other information in your response, just the name of the active ingredient (neither a 'the active ingredient is' nor 'the active ingredient of the drug is' prefix)."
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
        temperature=0.7,
        top_p=0.9,
    )

    # Decode the output tokens to text
    out = outputs[0][input_length:]
    response = tokenizer.decode(out, skip_special_tokens=True).strip()
    r = clean_assistant_prefix(response)
    #r = response.split("assistant")[-1].strip()
    r = re.sub(r"[^a-zA-Z0-9\s]", "", r)  # rimuovi punteggiatura
    return r


def find_match(drug_name,model,tokenizer):
    _, pa = find_best_match(drug_name, pharma)
    if pa is None:

        parz = pcp.get_compounds(drug_name, "name")

        if parz:
            c0 = parz[0]

            # PROVARE prima con i sinonimi (tollerante ai timeout)
            synonyms = safe_get_synonyms_by_cid(c0.cid)

            # Fallback robusti se la lista è vuota o mancano campi
            pa = (
                    (synonyms[0] if synonyms else None)
            )

            # Mantieni il tuo regex "… and …"
            match = re.match(r"^(.*?)\s+and\s+.*$", pa)
            pa = match.group(1) if match else pa
        else:

            pa = find_pa_llm(model,tokenizer,drug_name)
            print("llm: "+pa)

    estrai_gerachia_termini(gerarchia, [])
    res = find_best_match_hierachy(pa, results)
    if res is not None:
        return res
    else:
        return pa



