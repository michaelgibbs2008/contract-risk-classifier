"""
Contract sentence classifier: favorable / neutral / unfavorable to the BUYER.

One file, run in stages. Each stage reads the file(s) the previous stage wrote.

    python contract_classifier.py sentences   # 1. split the contracts into sentences  -> sentences.csv
    python contract_classifier.py clean       # 2. drop junk rows                       -> sentences_clean.csv
    python contract_classifier.py pilot       # (optional) label 30 Atmos sentences and print them
    python contract_classifier.py label       # 3. LLM labels every sentence (resumable) -> labels.csv
    python contract_classifier.py sheet       # 4. make the hand-labeling sheet          -> to_label.csv
    python contract_classifier.py baselines   # 5. majority + TF-IDF baselines           -> tfidf_test_preds.csv
    python contract_classifier.py bert        # 6. fine-tune DistilBERT                  -> bert_test_preds.csv
    python contract_classifier.py evaluate    # 7. score everything against YOUR labels  (needs to_label_done.csv)
    python contract_classifier.py classify "Seller shall indemnify Buyer against all claims."

In Jupyter, the same thing works with:   %run contract_classifier.py baselines
or you can import it and call the stage functions directly:
    import contract_classifier as cc;  cc.stage_baselines()

Needs: pandas, numpy, scikit-learn, requests (stages 1-5, 7); torch + transformers (stage 6, classify).
The Anthropic API key is never stored in this file: the label stage reads the ANTHROPIC_API_KEY
environment variable, or asks you to type it (hidden) the first time.
"""
import csv, json, os, re, sys, time

import numpy as np
import pandas as pd

# =====================================================================================
# 1. SETTINGS: everything you might want to change is in this section
# =====================================================================================

CUAD_FOLDER = next((dp for dp, _, _ in os.walk(".") if os.path.basename(dp) == "full_contract_txt"), None)

LABELS = ["favorable", "neutral", "unfavorable"]     # fixed order used everywhere

LLM_MODEL = "claude-sonnet-4-6"
LLM_BATCH = 25                                       # sentences per API call

BERT_MODEL = "distilbert-base-uncased"
BERT_MAX_LEN = 128                                   # tokens; longer sentences are cut off
BERT_EPOCHS, BERT_BATCH, BERT_LR, SEED = 3, 16, 5e-5, 42
BERT_DIR = "distilbert_contracts"                    # where the trained model is saved

# One row per contract. The file-name prefix identifies the contract everywhere else.
#   buyer / seller        : how the prompt describes each party to the LLM labeler
#   buyer_names / seller_names : exact names to replace with BUYER / SELLER (masking)
#   test                  : True = held out for testing, never trained on
# Range Resources and Penntex are two agreements between the same parties, so both stay in training.
CONTRACTS = {
    "ATMOSENERGYCORP": dict(
        file="ATMOSENERGYCORP_11_22_2002-EX-10.17-TRANSPORTATION SERVICE AGREEMENT.txt",
        buyer="Shipper (Associated Natural Gas Company / Arkansas Western Gas Company)",
        seller="Transporter (Arkansas Western Pipeline Company)",
        buyer_names=["Associated Natural Gas Company", "Arkansas Western Gas Company", "Shipper"],
        seller_names=["Arkansas Western Pipeline Company", "Transporter"], test=False),
    "BELLRINGBRANDS": dict(
        file="BELLRINGBRANDS,INC_02_07_2020-EX-10.18-MASTER SUPPLY AGREEMENT.txt",
        buyer="PNC", seller="Supplier",
        buyer_names=["PNC"], seller_names=["Supplier"], test=False),
    "BELLICUMPHARMACEUTICALS": dict(
        file="BELLICUMPHARMACEUTICALS,INC_05_07_2019-EX-10.1-Supply Agreement.txt",
        buyer="Bellicum", seller="Miltenyi",
        buyer_names=["Bellicum"], seller_names=["Miltenyi"], test=False),
    "BIOFRONTERAAG": dict(
        file="BIOFRONTERAAG_04_29_2019-EX-4.17-SUPPLY AGREEMENT.txt",
        buyer="CUTANEA (Cutanea Life Sciences, Inc.)",
        seller="Ferrer (Ferrer Internacional, S.A.), the Supplier",
        buyer_names=["Cutanea Life Sciences, Inc.", "CUTANEA", "Cutanea"],
        seller_names=["Ferrer Internacional, S.A.", "Ferrer", "Supplier"], test=False),
    "AgapeAtpCorp": dict(
        file="AgapeAtpCorp_20191202_10-KA_EX-10.1_11911128_EX-10.1_Supply Agreement.txt",
        buyer="the Customer (Agape ATP International Holding Limited)",
        seller="the Manufacturer (Organic Preparations Inc.)",
        buyer_names=["Agape ATP International Holding Limited", "Customer"],
        seller_names=["Organic Preparations Inc.", "Manufacturer"], test=False),
    "RangeResourcesLouisianaInc": dict(
        file="RangeResourcesLouisianaInc_20150417_8-K_EX-10.5_9045501_EX-10.5_Transportation Agreement.txt",
        buyer="Shipper (MRD Operating LLC)",
        seller="Carrier (PennTex North Louisiana Operating, LLC)",
        buyer_names=["MRD Operating LLC", "Shipper"],
        seller_names=["PennTex North Louisiana Operating, LLC", "Carrier"], test=False),
    "PenntexMidstreamPartnersLp": dict(
        file="PenntexMidstreamPartnersLp_20150416_S-1A_EX-10.4_9042833_EX-10.4_Transportation Agreement.txt",
        buyer="Customer (MRD Operating LLC)",
        seller="Transporter (PennTex North Louisiana Operating, LLC)",
        buyer_names=["MRD Operating LLC", "Customer"],
        seller_names=["PennTex North Louisiana Operating, LLC", "Transporter"], test=False),
    "Apollo Endosurgery": dict(
        file="Apollo Endosurgery - Manufacturing and Supply Agreement.txt",
        buyer="APOLLO (Apollo Endosurgery)",
        seller="ESTABLISHMENT (Establishment Labs, S.A.), the manufacturer",
        buyer_names=["APOLLO", "Apollo"],
        seller_names=["Establishment Labs", "ESTABLISHMENT", "Establishment"], test=True),
    "MPLXLP": dict(
        file="MPLXLP_06_17_2015-EX-10.1-TRANSPORTATION SERVICES AGREEMENT.txt",
        buyer="Shipper (Marathon Petroleum Company LP)",
        seller="MPL (Marathon Pipe Line LLC), the pipeline operator",
        buyer_names=["Marathon Petroleum Company LP", "Marathon Petroleum Company", "Shipper"],
        seller_names=["Marathon Pipe Line LLC", "MPL"], test=True),
    "ENTERPRISEPRODUCTSPARTNERSLP": dict(
        file="ENTERPRISEPRODUCTSPARTNERSLP_07_08_1998-EX-10.3-TRANSPORTATION CONTRACT.txt",
        buyer="Shipper (Enterprise Products Operating L.P.)",
        seller="Carrier (Enterprise Transportation Company)",
        buyer_names=["Enterprise Products Operating L.P.", "Shipper"],
        seller_names=["Enterprise Transportation Company", "Carrier"], test=True),
}
TEST_PREFIXES = tuple(p for p, c in CONTRACTS.items() if c["test"])

# The labeling guide ("guide v1") exactly as it was used to label all 2,403 sentences.
# NOTE: the first block lists "the Buyer's payment obligations" as an unfavorable example, but the
# additional rules below say paying the price is NEUTRAL. The later rule is the one the model
# mostly followed, yet the conflict is real and is a likely cause of some disagreement with the
# human labels. A fixed guide would be "guide v2": change it here, re-label, and re-score.
GUIDE = """Label each sentence by its effect on the BUYER, using only what the sentence itself says.
The Buyer is the party paying for the goods or services.

favorable: gives the Buyer a right, protection, remedy or benefit, or reduces the Buyer's obligation, cost or risk.
  Examples: Seller warranties and indemnities; the Buyer's right to terminate or reject; Seller liability for delay or defects.
unfavorable: imposes an obligation, cost, liability or restriction on the Buyer, or limits the Buyer's remedies.
  Examples: the Buyer's payment obligations and minimum purchase commitments; a cap on the Seller's liability or a warranty disclaimer;
  exclusivity or non-compete binding the Buyer; the Seller's right to terminate or suspend.
neutral: no net effect on the Buyer, or not substantive.
  Examples: definitions, recitals, headings, cross-references, notices, counterparts, governing law; mutual provisions that tilt neither way.

Tie-breaks: a mutual obligation is neutral unless clearly asymmetric in practice. A fragment or heading is neutral.
If you genuinely cannot tell, pick the closest label and set uncertain to true.

Additional rules:
- Definitions are ALWAYS neutral, even when the defined term mentions an obligation.
- Incorporation of other documents by reference is neutral.
- Either party performing its own core obligations (paying the price, delivering the goods or services, manufacturing, maintaining the records or inventory needed to perform) is the basic exchange and is NEUTRAL.
- favorable = a protection or remedy for the Buyer BEYOND the basic exchange: warranties, indemnities, Seller liability for its own fault, quality or compliance assurances, audit and inspection rights, Buyer termination or rejection rights, price protection.
- unfavorable = a burden or risk on the Buyer BEYOND the basic exchange: liability caps, warranty disclaimers, one-sided termination or suspension rights, price-change rights, minimum purchase commitments, exclusivity.
- If the sentence is a fragment of a longer list (starts lowercase, or ends with '; or' or ';'), you cannot see the clause it belongs to: give your best guess and set uncertain to true."""

# Files written by the stages
F_SENTENCES, F_CLEAN, F_LABELS = "sentences.csv", "sentences_clean.csv", "labels.csv"
F_SHEET, F_SHEET_DONE = "to_label.csv", "to_label_done.csv"
F_TFIDF_PREDS, F_BERT_PREDS = "tfidf_test_preds.csv", "bert_test_preds.csv"


def contract_info(contract_file):
    """Look up a contract's settings from its file name."""
    for prefix, info in CONTRACTS.items():
        if contract_file.startswith(prefix):
            return info
    raise KeyError(f"No settings for {contract_file}")


# =====================================================================================
# 2. STAGE 1: split each contract into sentences
#    Contract text is hard-wrapped, has page headers, clause numbers and abbreviations
#    ("Inc.", "U.S.") that fool a simple split on periods.
# =====================================================================================

_PROTECT = [   # hide the periods in abbreviations so they are not treated as sentence ends
    (r"\b(Inc|Corp|Co|Ltd|No|Nos|Sec|Art|St|vs|etc|Dept|Mfg|Intl|Mr|Ms|Mrs|Dr)\.", r"\1<DOT>"),
    (r"\bU\.S\.", "U<DOT>S<DOT>"),
    (r"\bi\.e\.", "i<DOT>e<DOT>"),
    (r"\be\.g\.", "e<DOT>g<DOT>"),
]
# a sentence ends at . ? ! (optionally followed by a quote) if the next word starts with a capital
_SPLIT = re.compile(r'(?:(?<=[.?!])|(?<=[.?!]["\u201d\']))\s+(?=["\u201c\'(\[]?[A-Z])')
# leading clause numbers like "3.2", "(a)", "B."
_CLAUSE = re.compile(r'^((?:\d+(?:\.\d+)*\.?|\([a-zA-Z0-9]{1,4}\)|[A-Z]\.)\s+)+')
_SOURCE_LINE = re.compile(r"^\s*Source:.*$", re.MULTILINE)


def paragraphs(text):
    """Remove page headers, collapse whitespace, split at blank lines.
    A paragraph that starts lowercase continues the previous one (a page break cut a sentence in two)."""
    text = _SOURCE_LINE.sub("", text.replace("\r", ""))
    paras = []
    for p in re.split(r"\n\s*\n", text):
        p = re.sub(r"\s+", " ", p).strip()
        if not p:
            continue
        if paras and p[0].islower():
            paras[-1] += " " + p
        else:
            paras.append(p)
    return paras


def split_paragraph(par):
    for pattern, repl in _PROTECT:
        par = re.sub(pattern, repl, par)
    for s in _SPLIT.split(par):
        yield s.replace("<DOT>", ".").strip()


def _is_heading(s):
    letters = [c for c in s if c.isalpha()]
    return len(s.split()) < 12 and letters and s.upper() == s


def contract_to_sentences(text, min_words=6):
    """Return [(clause_number, sentence)], skipping headings and fragments under min_words."""
    out = []
    for par in paragraphs(text):
        for s in split_paragraph(par):
            m = _CLAUSE.match(s)
            clause = m.group(0).strip() if m else ""
            body = s[m.end():].strip() if m else s
            if len(body.split()) < min_words or _is_heading(body):
                continue
            out.append((clause, body))
    return out


def stage_sentences(folder=CUAD_FOLDER, out_csv=F_SENTENCES):
    rows = []
    for info in CONTRACTS.values():
        with open(os.path.join(folder, info["file"]), encoding="utf-8", errors="ignore") as f:
            sents = contract_to_sentences(f.read())
        print(f"{info['file'][:60]:60s} {len(sents)} sentences")
        rows += [(info["file"], i, clause, body) for i, (clause, body) in enumerate(sents)]
    pd.DataFrame(rows, columns=["contract", "sent_id", "clause", "text"]).to_csv(out_csv, index=False)
    print(len(rows), "sentences written to", out_csv)


# =====================================================================================
# 3. STAGE 2: remove junk rows (rate tables, signature blocks, blank form fields)
#    Junk is easy to call "neutral", so leaving it in would inflate every score.
# =====================================================================================

def stage_clean(in_csv=F_SENTENCES, out_csv=F_CLEAN):
    df = pd.read_csv(in_csv).fillna("")
    alpha_ratio = df.text.apply(lambda s: sum(c.isalpha() for c in s) / max(1, len(s.replace(" ", ""))))
    alpha_words = df.text.apply(lambda s: sum(w.isalpha() for w in s.split()))
    junk = (alpha_ratio < 0.6) | (alpha_words < 5)       # mostly symbols/digits, or under 5 real words
    print(junk.sum(), "junk rows of", len(df))
    print(df[junk].text.str[:70].head(12).to_string())
    df[~junk].to_csv(out_csv, index=False)
    print(len(df) - junk.sum(), "clean sentences written to", out_csv)


# =====================================================================================
# 4. STAGE 3: LLM labels (Claude reads the guide and labels batches of sentences)
#    Defensive on purpose: validates every reply, retries, and resumes after a crash.
# =====================================================================================

def build_prompt(contract, batch):
    info = contract_info(contract)
    items = [{"id": int(i), "text": t} for i, t in batch]
    return (
        "You are labeling sentences from a commercial contract.\n"
        f"The Buyer is: {info['buyer']}.\nThe Seller is: {info['seller']}.\n\n{GUIDE}\n\n"
        "Respond with ONLY a JSON array, one object per sentence, in the same order, no other text:\n"
        '{"id": <int>, "label": "favorable|neutral|unfavorable", "uncertain": true|false, "reason": "<10 words max>"}\n\n'
        "Sentences:\n" + json.dumps(items, ensure_ascii=False)
    )


def call_llm(prompt):
    """One call to the Anthropic Messages API. temperature 0 makes answers repeatable."""
    import requests
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:                                       # the key is typed, never saved in the code
        import getpass
        key = os.environ["ANTHROPIC_API_KEY"] = getpass.getpass("Anthropic API key: ")
    r = requests.post(
        "https://api.anthropic.com/v1/messages",
        headers={"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
        json={"model": LLM_MODEL, "max_tokens": 4096, "temperature": 0,
              "messages": [{"role": "user", "content": prompt}]},
        timeout=60)
    if r.status_code != 200:
        raise RuntimeError(f"API {r.status_code}: {r.text[:300]}")
    return "".join(b.get("text", "") for b in r.json()["content"] if b.get("type") == "text")


def parse_labels(text, expected_ids):
    """Turn the model's JSON reply into {id: (label, uncertain, reason)}; raise if anything is off."""
    m = re.search(r"\[.*\]", text, re.DOTALL)
    if not m:
        raise ValueError("no JSON array in response")
    got = {}
    for o in json.loads(m.group(0)):
        label = str(o.get("label", "")).strip().lower()
        if label not in LABELS:
            raise ValueError(f"bad label {label!r}")
        got[int(o["id"])] = (label, bool(o.get("uncertain", False)), str(o.get("reason", ""))[:120])
    missing = set(expected_ids) - set(got)
    if missing:
        raise ValueError(f"missing ids {sorted(missing)[:5]}")
    return got


def label_batch(contract, batch, llm=call_llm, retries=3):
    ids = [int(i) for i, _ in batch]
    prompt = build_prompt(contract, batch)
    print(f"  sending {len(batch)} sentences to {LLM_MODEL}...", flush=True)
    last = None
    for attempt in range(retries):
        try:
            return parse_labels(llm(prompt), ids)
        except Exception as e:
            last = e
            print(f"  attempt {attempt + 1} failed: {type(e).__name__}: {str(e)[:200]}", flush=True)
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"batch failed after {retries} tries: {last}")


def label_sentences(sentences_csv, out_csv, llm=call_llm, only_prefix=None, limit=None):
    """Label every sentence, appending to out_csv after each batch. Re-running skips finished rows."""
    df = pd.read_csv(sentences_csv).fillna("")
    if only_prefix:
        df = df[df["contract"].str.startswith(only_prefix)]
    done = set()
    if os.path.exists(out_csv):
        prev = pd.read_csv(out_csv)
        done = set(zip(prev["contract"], prev["sent_id"]))
    new_file = not os.path.exists(out_csv)
    with open(out_csv, "a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if new_file:
            w.writerow(["contract", "sent_id", "clause", "text", "label", "uncertain", "reason"])
        for contract, g in df.groupby("contract", sort=False):
            g = g[[(contract, i) not in done for i in g["sent_id"]]]
            if limit:
                g = g.head(limit)
            rows = list(zip(g["sent_id"], g["text"], g["clause"]))
            for k in range(0, len(rows), LLM_BATCH):
                chunk = rows[k:k + LLM_BATCH]
                res = label_batch(contract, [(i, t) for i, t, _ in chunk], llm=llm)
                for i, t, c in chunk:
                    label, unc, why = res[int(i)]
                    w.writerow([contract, i, c, t, label, unc, why])
                fh.flush()
                print(f"{contract[:45]:45s} {min(k + LLM_BATCH, len(rows))}/{len(rows)}")


def stage_pilot(n=30, prefix="ATMOSENERGYCORP", out_csv="pilot_labels.csv"):
    """Label a handful of sentences and print them, to read the model's work before the full run."""
    if os.path.exists(out_csv):
        os.remove(out_csv)
    label_sentences(F_CLEAN if os.path.exists(F_CLEAN) else F_SENTENCES, out_csv, only_prefix=prefix, limit=n)
    d = pd.read_csv(out_csv)
    for _, r in d.iterrows():
        print(f"[{r['label'].upper()}{' (?)' if r['uncertain'] else ''}] {r['text'][:160]}\n    -> {r['reason']}\n")
    print(d["label"].value_counts())


def stage_label():
    label_sentences(F_CLEAN, F_LABELS)
    d = pd.read_csv(F_LABELS).fillna("")
    print(len(d), "labeled")
    print(d.label.value_counts())
    print("uncertain:", d.uncertain.astype(str).eq("True").sum())


# =====================================================================================
# 5. SHARED DATA LOADING: attach masked text and the train/test split
#    Masking replaces each contract's party names with BUYER / SELLER so a model learns
#    the pattern ("SELLER shall indemnify BUYER") and not the company names.
#    The split is by whole contract so test sentences never have near-twins in training.
# =====================================================================================

def mask(text, contract):
    info = contract_info(contract)
    for names, tag in ((info["buyer_names"], "BUYER"), (info["seller_names"], "SELLER")):
        pattern = r"(?<!\w)(" + "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True)) + r")(?!\w)"
        text = re.sub(pattern, tag, text)
    return text


def load_labeled():
    """labels.csv plus a text_masked column, split into (all, train, test)."""
    d = pd.read_csv(F_LABELS).fillna("")
    d["text_masked"] = [mask(t, c) for t, c in zip(d.text, d.contract)]
    is_test = d.contract.str.startswith(TEST_PREFIXES)
    return d, d[~is_test].copy(), d[is_test].copy()


# =====================================================================================
# 6. STAGE 4: the hand-labeling sheet (a random 36.7% of each test contract, shuffled)
#    Open to_label.csv in Excel, fill my_label with f / n / u (add "?" if unsure),
#    and save it as to_label_done.csv.
# =====================================================================================

def stage_sheet():
    _, _, test = load_labeled()
    sample = pd.concat([g.sample(frac=0.367, random_state=7) for _, g in test.groupby("contract")])
    sample = sample.sample(frac=1, random_state=7)                 # shuffle across contracts
    sheet = sample[["contract", "sent_id", "text"]].copy()
    sheet["buyer"] = sheet.contract.apply(lambda c: contract_info(c)["buyer"])
    sheet["my_label"] = ""
    sheet.to_csv(F_SHEET, index=False, encoding="utf-8-sig")
    print(len(sheet), "sentences written to", F_SHEET)


# =====================================================================================
# 7. STAGE 5: baselines. A fancy model only means something if it beats a simple one.
# =====================================================================================

def report(name, y_true, y_pred):
    from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
    print(f"\n=== {name} ===")
    print("accuracy:", round(accuracy_score(y_true, y_pred), 3),
          "| macro-F1:", round(f1_score(y_true, y_pred, average="macro", zero_division=0), 3))
    print(classification_report(y_true, y_pred, labels=LABELS, digits=3, zero_division=0))
    print(pd.DataFrame(confusion_matrix(y_true, y_pred, labels=LABELS),
                       index=[f"true_{l}" for l in LABELS], columns=[f"pred_{l}" for l in LABELS]))


def _tfidf_lr(train_text, train_label, test_text):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    X_train, X_test = vec.fit_transform(train_text), vec.transform(test_text)
    lr = LogisticRegression(max_iter=2000, class_weight="balanced").fit(X_train, train_label)
    return vec, lr, lr.predict(X_test)


def _print_top_words(vec, lr, k=12):
    """The words each class leans on: this is how name-memorizing and the 'seller shall' shortcut show up."""
    names = np.array(vec.get_feature_names_out())
    for i, c in enumerate(lr.classes_):
        print(f"\ntop words for {c}: {', '.join(names[np.argsort(lr.coef_[i])[-k:][::-1]])}")


def stage_baselines():
    from sklearn.dummy import DummyClassifier
    _, train, test = load_labeled()
    print(len(train), "train /", len(test), "test sentences")

    majority = DummyClassifier(strategy="most_frequent").fit(train.text, train.label)
    report("Always guess the most common label", test.label, majority.predict(test.text))

    vec, lr, pred = _tfidf_lr(train.text, train.label, test.text)
    report("Word counts (TF-IDF + logistic regression), raw text", test.label, pred)
    _print_top_words(vec, lr)

    vec2, lr2, pred2 = _tfidf_lr(train.text_masked, train.label, test.text_masked)
    report("Word counts, party names masked", test.label, pred2)
    _print_top_words(vec2, lr2)

    pd.DataFrame({"contract": test.contract.values, "sent_id": test.sent_id.values,
                  "tfidf": pred2}).to_csv(F_TFIDF_PREDS, index=False)
    print("\nmasked predictions saved to", F_TFIDF_PREDS)


# =====================================================================================
# 8. STAGE 6: fine-tune DistilBERT (takes a while on CPU; prints progress and an ETA)
#    DistilBERT already knows English. We teach it our three labels on the training set,
#    then score the test set once. No tuning on the test set.
# =====================================================================================

def _batches(ids, labels, bs, pad_id, shuffle, rng):
    """Turn lists of token ids into padded tensors, a few sentences at a time."""
    import torch
    idx = np.arange(len(ids))
    if shuffle:
        rng.shuffle(idx)
    for s in range(0, len(idx), bs):
        b = idx[s:s + bs]
        width = max(len(ids[i]) for i in b)
        x = torch.full((len(b), width), pad_id, dtype=torch.long)
        mask_ = torch.zeros((len(b), width), dtype=torch.long)
        for r, i in enumerate(b):
            x[r, :len(ids[i])] = torch.tensor(ids[i])
            mask_[r, :len(ids[i])] = 1
        y = torch.tensor([labels[i] for i in b]) if labels is not None else None
        yield x, mask_, y


def predict_probs(model, ids, pad_id, bs=64):
    """Softmax turns the model's three raw scores into three numbers that sum to 1."""
    import torch
    model.eval()
    out = []
    with torch.no_grad():
        for x, m, _ in _batches(ids, None, bs, pad_id, False, None):
            out.append(torch.softmax(model(input_ids=x, attention_mask=m).logits, dim=-1))
    return torch.cat(out).numpy()


def finetune(model, tok, texts, labels):
    import torch
    from transformers import get_linear_schedule_with_warmup
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    ids = tok(list(texts), truncation=True, max_length=BERT_MAX_LEN)["input_ids"]
    y = np.array([LABELS.index(l) for l in labels])

    # rarer labels get a bigger penalty for mistakes, otherwise the model drifts toward "neutral"
    weights = torch.tensor(len(y) / (3 * np.bincount(y, minlength=3)), dtype=torch.float)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.AdamW(model.parameters(), lr=BERT_LR, weight_decay=0.01)
    total = ((len(ids) + BERT_BATCH - 1) // BERT_BATCH) * BERT_EPOCHS
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)   # ramp up 10%, then decay to 0

    t0, step = time.time(), 0
    for ep in range(BERT_EPOCHS):
        model.train()
        run_loss, n = 0.0, 0
        for x, m, yb in _batches(ids, y.tolist(), BERT_BATCH, tok.pad_token_id, True, rng):
            opt.zero_grad()
            loss = loss_fn(model(input_ids=x, attention_mask=m).logits, yb)
            loss.backward()                                          # how should each number change?
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # keep any one update from being huge
            opt.step(); sched.step()                                 # nudge the numbers
            run_loss += loss.item(); n += 1; step += 1
            if step % 20 == 0:
                el = time.time() - t0
                print(f"  epoch {ep + 1}/{BERT_EPOCHS} step {step}/{total}  loss {run_loss / n:.3f}  "
                      f"elapsed {el / 60:.1f} min  ETA {el / step * (total - step) / 60:.1f} min", flush=True)
        print(f"epoch {ep + 1} done, mean train loss {run_loss / n:.3f}", flush=True)
    return model


def stage_bert():
    from sklearn.metrics import f1_score
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    _, train, test = load_labeled()

    tok = AutoTokenizer.from_pretrained(BERT_MODEL)
    lens = np.array([len(x) for x in tok(list(train.text_masked), truncation=False)["input_ids"]])
    print(f"token lengths: median {int(np.median(lens))}, 95th pct {int(np.percentile(lens, 95))}, "
          f"{(lens > BERT_MAX_LEN).mean():.1%} of training sentences exceed {BERT_MAX_LEN} tokens and get truncated")

    model = AutoModelForSequenceClassification.from_pretrained(BERT_MODEL, num_labels=3)
    model = finetune(model, tok, train.text_masked, train.label)

    test_ids = tok(list(test.text_masked), truncation=True, max_length=BERT_MAX_LEN)["input_ids"]
    probs = predict_probs(model, test_ids, tok.pad_token_id)
    pred = np.array(LABELS)[probs.argmax(1)]

    out = test[["contract", "sent_id", "text", "text_masked", "label"]].rename(columns={"label": "llm_label"}).copy()
    out["bert_pred"] = pred
    for i, l in enumerate(LABELS):
        out[f"p_{l}"] = probs[:, i]
    out.to_csv(F_BERT_PREDS, index=False)
    model.save_pretrained(BERT_DIR); tok.save_pretrained(BERT_DIR)      # ~260 MB: do not upload to a repo
    report("DistilBERT, party names masked (vs LLM labels, preliminary)", test.label, pred)

    # does BERT do better where the subject ("BUYER shall...") doesn't give the answer away?
    has_subj = _has_subject(test.text_masked).values
    print(f"\n{has_subj.sum()} test sentences start with a BUYER/SELLER-shall style subject; {(~has_subj).sum()} do not")
    for name, sel in (("BUYER/SELLER-shall sentences", has_subj), ("all other sentences", ~has_subj)):
        print(f"{name:32s} DistilBERT macro-F1 "
              f"{f1_score(test.label[sel], pred[sel], average='macro', zero_division=0):.3f}")


def _has_subject(masked_text):
    pat = r"\b(?:BUYER|SELLER)\b(?:'s)? (?:shall|will|may|agrees|is responsible|must)"
    return pd.Series(masked_text).str.contains(pat)


# =====================================================================================
# 9. STAGE 7: grade everything against YOUR hand labels (the honest scoreboard)
#    Earlier scores compared models to the LLM's labels, which only shows how well a model
#    copies the LLM. Your labels are the closest thing to ground truth.
# =====================================================================================

def _bootstrap(y, p, stat, n=2000, seed=0):
    """Re-score n random re-draws of the sentences to get a 95% range."""
    rng = np.random.default_rng(seed)
    y, p = np.array(y), np.array(p)
    vals = [stat(y[i], p[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(n))]
    return tuple(round(float(v), 3) for v in np.percentile(vals, [2.5, 97.5]))


def stage_evaluate():
    from sklearn.metrics import cohen_kappa_score, f1_score, confusion_matrix, classification_report

    def macro_f1(y, p):
        return f1_score(y, p, average="macro", labels=LABELS, zero_division=0)

    def kappa(y, p):
        return cohen_kappa_score(y, p, labels=LABELS)

    h = pd.read_csv(F_SHEET_DONE).fillna("")
    h["raw"] = h.my_label.astype(str).str.strip().str.lower()
    h["h_unsure"] = h.raw.str.endswith("?")
    h["human"] = h.raw.str.rstrip("?").map({"f": "favorable", "n": "neutral", "u": "unfavorable"})
    print(len(h), "rows |", int(h.human.isna().sum()), "blank or invalid labels")
    print(h.human.value_counts().to_dict(), "| unsure:", int(h.h_unsure.sum()))

    llm = pd.read_csv(F_LABELS).fillna("")[["contract", "sent_id", "text", "label", "uncertain"]]
    llm = llm.rename(columns={"label": "llm"})
    m = h.drop(columns=["text"], errors="ignore").merge(llm, on=["contract", "sent_id"], how="left")
    m = m.merge(pd.read_csv(F_TFIDF_PREDS), on=["contract", "sent_id"], how="left")
    m = m.merge(pd.read_csv(F_BERT_PREDS)[["contract", "sent_id", "bert_pred"]].rename(columns={"bert_pred": "bert"}),
                on=["contract", "sent_id"], how="left")

    print("\nAgainst YOUR labels (95% bootstrap ranges):")
    for name, col in (("LLM (Claude)", "llm"), ("TF-IDF + LR (masked)", "tfidf"), ("DistilBERT (masked)", "bert")):
        y, p = m.human, m[col]
        print(f"{name:24s} accuracy {(y == p).mean():.3f} | macro-F1 {macro_f1(y, p):.3f} "
              f"{_bootstrap(y, p, macro_f1)} | kappa {kappa(y, p):.3f} {_bootstrap(y, p, kappa)}")

    print("\nHuman (rows) vs LLM (columns):")
    print(pd.DataFrame(confusion_matrix(m.human, m.llm, labels=LABELS),
                       index=[f"human_{l}" for l in LABELS], columns=[f"llm_{l}" for l in LABELS]))
    print(classification_report(m.human, m.llm, labels=LABELS, digits=3, zero_division=0))

    # is BERT really better than word counts? compare them on the SAME sentences
    y, a, b = m.human.values, m.bert.values, m.tfidf.values
    rng = np.random.default_rng(0)
    diffs = [macro_f1(y[i], a[i]) - macro_f1(y[i], b[i])
             for i in (rng.integers(0, len(y), len(y)) for _ in range(2000))]
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    print(f"DistilBERT minus TF-IDF, macro-F1: {np.mean(diffs):+.3f}   95% range ({lo:+.3f}, {hi:+.3f})")
    print("both right:", int(((a == y) & (b == y)).sum()), "| only BERT right:", int(((a == y) & (b != y)).sum()),
          "| only TF-IDF right:", int(((a != y) & (b == y)).sum()), "| both wrong:", int(((a != y) & (b != y)).sum()))

    # the biggest disagreement: you said neutral, the LLM said unfavorable
    dis = m[(m.human == "neutral") & (m.llm == "unfavorable")]
    print(f"\n{len(dis)} sentences you called NEUTRAL that the LLM called UNFAVORABLE (first 20):\n")
    for _, r in dis.head(20).iterrows():
        print(f"[{r.contract[:10]}] {str(r.text)[:230]}\n")


# =====================================================================================
# 10. DEMO: type a sentence, get the three percentages (uses the saved model)
# =====================================================================================

def classify(sentence, buyer_names=(), seller_names=()):
    """Pass real party names so they can be masked, or just write BUYER / SELLER yourself."""
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    tok = AutoTokenizer.from_pretrained(BERT_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(BERT_DIR).eval()
    for names, tag in ((buyer_names, "BUYER"), (seller_names, "SELLER")):
        for n in sorted(names, key=len, reverse=True):
            sentence = re.sub(r"(?<!\w)" + re.escape(n) + r"(?!\w)", tag, sentence)
    x = tok(sentence, truncation=True, max_length=BERT_MAX_LEN, return_tensors="pt")
    with torch.no_grad():
        p = torch.softmax(model(**x).logits, dim=-1)[0]
    print(sentence)
    for label, v in zip(LABELS, p):
        print(f"  {label:12s} {v:.0%}")


# =====================================================================================
# Run a stage from the command line (or %run in Jupyter)
# =====================================================================================

STAGES = {"sentences": stage_sentences, "clean": stage_clean, "pilot": stage_pilot, "label": stage_label,
          "sheet": stage_sheet, "baselines": stage_baselines, "bert": stage_bert, "evaluate": stage_evaluate}

if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else ""
    if arg in STAGES:
        STAGES[arg]()
    elif arg == "classify" and len(sys.argv) > 2:
        classify(" ".join(sys.argv[2:]))
    else:
        print(__doc__)
