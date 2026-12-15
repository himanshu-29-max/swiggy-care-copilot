# Ticket Text Classification Report (Part C)

## 1. Text Cleaning and Preprocessing (`src/text.py`)

`clean_text(s)` lowercases, removes URLs, order references (`order #ORD000123`), `@mentions`, `#hashtags`, punctuation, and digits, and splits into word tokens. Across all 900 tickets in `data/raw/tickets.csv`, `clean_text` leaves zero URLs, mentions, hashtags, order references, punctuation, or digits.

### Five Original Tickets vs Cleaned Form

| # | Original Ticket | Cleaned (`clean_text`) | Preprocessed (`preprocess`) |
| --- | --- | --- | --- |
| 0 | `I was promised a refund but nothing has come back to my account, very disappointed!!!` | `i was promised a refund but nothing has come back to my account very disappointed` | `promis refund come account disappoint` |
| 1 | `GOT PANEER INSTEAD OF CHICKEN, WRONG ITEM DELIVERED, THIS IS URGENT` | `got paneer instead of chicken wrong item delivered this is urgent` | `got paneer instead chicken wrong item deliv urgent` |
| 2 | `CARD WAS CHARGED AND THE APP SAYS PAYMENT PENDING, THIS IS URGENT` | `card was charged and the app says payment pending this is urgent` | `card charg app say payment pend urgent` |
| 3 | `incomplete order delivered, the raita is absent https://help.example.com/t/6474` | `incomplete order delivered the raita is absent` | `incomplet order deliv raita absent` |
| 4 | `order delayed by almost an hour, nobody is updating me, thanks` | `order delayed by almost an hour nobody is updating me thanks` | `order delay hour updat thank` |

### Stemming vs Lemmatization

I chose **Porter stemming** (`nltk.stem.PorterStemmer`) with `ENGLISH_STOP_WORDS`. Three words from this corpus where stemming and lemmatization differ:

1. `delivered` -> stem: `deliv` (lemma: `deliver`)
2. `freezing` -> stem: `freez` (lemma: `freeze`)
3. `vegetables` -> stem: `veget` (lemma: `vegetable`)

Stemming is fast, requires no external WordNet dictionary download, and collapses verb/noun variants like `delay`/`delayed` and `refund`/`refunded` into one feature token, which works well for short care-routing tickets.

## 2. Bag of Words, TF-IDF, and Manual Verification

- **Vocabulary size:** 170 unique preprocessed terms
- **BoW matrix shape:** `(900, 170)` — **96.13%** zero cells
- **TF-IDF matrix shape:** `(900, 170)` — **96.13%** zero cells

### Step-by-Step `tfidf_manual` Check

For ticket `doc_index = 0` (`['promis', 'refund', 'come', 'account', 'disappoint']`) and term `"refund"`:

- Term count in doc = 1, total terms in doc = 5 -> `tf = 1 / 5 = 0.200000`
- Total docs = 900, docs containing `"refund"` = 129 -> `idf = log(900 / 129) = 1.942582`
- `tf * idf = 0.200000 * 1.942582 = 0.388516` (matches `tfidf_manual(corpus, 0, "refund")` = `0.388516`)

**Top 5 terms in ticket 0 under `tfidf_manual`:**
`come` (0.716704), `promis` (0.562682), `account` (0.522548), `disappoint` (0.507943), `refund` (0.388516).

## 3. Class Balance

| Category | Count |
| --- | ---: |
| `app_or_account` | 150 |
| `food_quality` | 150 |
| `late_delivery` | 150 |
| `payment_failure` | 150 |
| `refund_status` | 150 |
| `wrong_or_missing_item` | 150 |

## 4. Classifier 1: TF-IDF + Logistic Regression

Split: 80/20 stratified on `category`, `random_state=42` (720 train, 180 test — 30 per class). Vectorizer fitted on training tickets only.

| Category | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| `app_or_account` | 0.9032 | 0.9333 | 0.9180 | 30 |
| `food_quality` | 1.0000 | 0.9333 | 0.9655 | 30 |
| `late_delivery` | 0.9355 | 0.9667 | 0.9508 | 30 |
| `payment_failure` | 0.9375 | 1.0000 | 0.9677 | 30 |
| `refund_status` | 1.0000 | 0.9000 | 0.9474 | 30 |
| `wrong_or_missing_item` | 0.9355 | 0.9667 | 0.9508 | 30 |
| **Macro-F1** | **0.9519** | **0.9500** | **0.9500** | **180** |

### 6 x 6 Confusion Matrix (rows = true, cols = predicted)

| True \ Pred | `app_or_account` | `food_quality` | `late_delivery` | `payment_failure` | `refund_status` | `wrong_or_missing_item` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `app_or_account` | 28 | 0 | 1 | 1 | 0 | 0 |
| `food_quality` | 1 | 28 | 0 | 0 | 0 | 1 |
| `late_delivery` | 1 | 0 | 29 | 0 | 0 | 0 |
| `payment_failure` | 0 | 0 | 0 | 30 | 0 | 0 |
| `refund_status` | 1 | 0 | 0 | 1 | 27 | 1 |
| `wrong_or_missing_item` | 0 | 0 | 1 | 0 | 0 | 29 |

## 5. Classifier 2: `all-MiniLM-L6-v2` + PyTorch MLP

Lightly cleaned (not stemmed) tickets were encoded with `all-MiniLM-L6-v2` (verified 384 columns). Architecture: `Linear(384, 128) -> ReLU -> Dropout(0.3) -> Linear(128, 6)` with `nn.CrossEntropyLoss` on raw logits, `Adam(lr=1e-3, weight_decay=1e-4)` for 120 epochs. I used both `Dropout(0.3)` and `weight_decay=1e-4` to prevent the network from memorizing the 720 training tickets.

### Training Loss (every 10 epochs)

| Epoch | Loss |
| ---: | ---: |
| 1 | 1.7929 |
| 10 | 1.6916 |
| 20 | 1.5242 |
| 30 | 1.3018 |
| 40 | 1.0498 |
| 50 | 0.7937 |
| 60 | 0.5861 |
| 70 | 0.4283 |
| 80 | 0.3355 |
| 90 | 0.2653 |
| 100 | 0.2189 |
| 110 | 0.1934 |
| 120 | 0.1671 |

Evaluated in `model.eval()` with `torch.no_grad()`: **Train Macro-F1 = 0.9667**, **Test Macro-F1 = 0.9667**. The loss drops smoothly from 1.7929 to 0.1671 without stalling, and train and test macro-F1 are identical (0.9667), showing no overfitting.

| Category | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| `app_or_account` | 0.9091 | 1.0000 | 0.9524 | 30 |
| `food_quality` | 1.0000 | 0.9333 | 0.9655 | 30 |
| `late_delivery` | 1.0000 | 0.9333 | 0.9655 | 30 |
| `payment_failure` | 1.0000 | 1.0000 | 1.0000 | 30 |
| `refund_status` | 0.9333 | 0.9333 | 0.9333 | 30 |
| `wrong_or_missing_item` | 0.9677 | 1.0000 | 0.9836 | 30 |
| **Macro-F1** | **0.9684** | **0.9667** | **0.9667** | **180** |

### 6 x 6 Confusion Matrix (MLP)

| True \ Pred | `app_or_account` | `food_quality` | `late_delivery` | `payment_failure` | `refund_status` | `wrong_or_missing_item` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `app_or_account` | 30 | 0 | 0 | 0 | 0 | 0 |
| `food_quality` | 1 | 28 | 0 | 0 | 1 | 0 |
| `late_delivery` | 1 | 0 | 28 | 0 | 1 | 0 |
| `payment_failure` | 0 | 0 | 0 | 30 | 0 | 0 |
| `refund_status` | 1 | 0 | 0 | 0 | 28 | 1 |
| `wrong_or_missing_item` | 0 | 0 | 0 | 0 | 0 | 30 |

## 6. Comparison, Error Analysis, and Routing Choice

| Category / Metric | TF-IDF + LR F1 | MiniLM + MLP F1 |
| --- | ---: | ---: |
| `app_or_account` | 0.9180 | 0.9524 |
| `food_quality` | 0.9655 | 0.9655 |
| `late_delivery` | 0.9508 | 0.9655 |
| `payment_failure` | 0.9677 | 1.0000 |
| `refund_status` | 0.9474 | 0.9333 |
| `wrong_or_missing_item` | 0.9508 | 0.9836 |
| **Macro-F1** | **0.9500** | **0.9667** |

### Five Distinct Misclassified Test Tickets

1. **MLP** (`true=food_quality`, `pred=app_or_account`): `"food quality was terrible, soggy and undercooked, also unable to update my delivery address in the application, kindly resolve"` — *Cause:* second distracting complaint (`delivery address in the application`) pulled the embedding toward `app_or_account`.
2. **MLP** (`true=late_delivery`, `pred=refund_status`): `"My order is very late, it was supposed to arrive 54 minutes ago, also where is my refund!!! https://help.example.com/t/4665"` — *Cause:* second distracting complaint (`where is my refund`) overrode the late-delivery clause.
3. **MLP** (`true=refund_status`, `pred=wrong_or_missing_item`): `"Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!!"` — *Cause:* second distracting complaint (`wrong item and forgot the extra side`) confused both classifiers.
4. **MLP** (`true=refund_status`, `pred=app_or_account`): `"cancelled my order last week and the money has not returned, also the app crashes every time I open the cart, thanks order #ORD000755 @support #worstservice"` — *Cause:* second distracting complaint (`app crashes every time I open the cart`).
5. **MLP** (`true=food_quality`, `pred=refund_status`): `"The food was cold and tasted stale when it arrived, also i was promised a refund but nothing has come back to my account, this is urgent!!!"` — *Cause:* second distracting complaint (`promised a refund`) plus vocabulary overlap around order dissatisfaction.

### Routing Choice for Parts E and F

I chose **TF-IDF + Logistic Regression (`models/ticket_tfidf_v1.pkl`)** inside `classify_ticket` for Parts E and F. Even though MiniLM + MLP is 0.0167 higher in macro-F1 (0.9667 vs 0.9500), both were compared on the test set (a known limitation), and TF-IDF + LR already hits 0.9500 macro-F1 with sub-millisecond CPU inference and zero neural dependency overhead per request. Calling `classify_ticket("my order has not arrived and it is late")` returns `("late_delivery", 0.5967)`.
