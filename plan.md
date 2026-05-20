# Plan projektu: klasyfikacja zgłoszeń helpdesk (NLP + API)

Dokument opisuje fazy od architektury po continuous learning. **Zaakceptowane rozszerzenia (pkt 1–7, 9)** są wpisane w odpowiednie fazy poniżej. **Backlog opcjonalny:** pkt 8 i 10 — na końcu pliku.

---

## Faza 1: Architektura i przygotowanie środowiska

Zanim napiszemy linijkę logiki, musimy zbudować solidny szkielet. W prawdziwych projektach nikt nie trzyma wszystkiego w jednym pliku `main.py`.

**Zadania dla Cursora / programisty:**

- Utworzenie wirtualnego środowiska (`venv`).
- Zbudowanie struktury katalogów: `data/raw/`, `data/processed/`, `src/models/`, `src/api/`, `src/utils/`, `notebooks/`, `tests/`.
- Wygenerowanie `requirements.txt` (Hugging Face Transformers, PyTorch, FastAPI, Pandas, Scikit-learn, Uvicorn, Pydantic, `python-dotenv`, `pytest`) — **przypięte wersje** pakietów (reprodukowalne środowisko).
- Konfiguracja przez **`.env`** + `python-dotenv` (plik lokalny, nie commitowany — lista zmiennych w dokumentacji projektu / u dewelopera); ścieżki do danych i checkpointu modelu wczytywane z konfiguracji, nie na sztywno w kodzie.

**Niuanse:** Konfiguracja logowania (moduł `logging` w Pythonie), aby każdy błąd w API był zapisywany w pliku (krytyczne na produkcji).

---

## Faza 2: Ingestion, czyszczenie i anonimizacja danych (kluczowe w pracy)

Wydobycie i przygotowanie tekstu do formy strawnej dla modelu.

**Zadania:**

- Wczytanie surowych danych (z CSV/bazy) z kodowaniem UTF-8.
- Połączenie kolumn (Temat + Opis).

**Niuanse — czyszczenie zaszumienia:** Skrypty usuwające stopki mailowe („Ta wiadomość jest poufna…”), usunięcie historii cytowań (wszystko po `>`), wycięcie znaczników HTML.

**Niuanse — anonimizacja (RODO):** Zastosowanie wyrażeń regularnych (regex) lub biblioteki Microsoft Presidio do podmiany adresów e-mail, numerów telefonów i IP na tokeny (np. `jan.kowalski@firma.pl` → `[EMAIL]`).

- Zapis oczyszczonych danych do `data/processed/`.

**Zakres zaakceptowany — testy:** `pytest` dla modułów czyszczenia i anonimizacji (regresje przy zmianie regexów / logiki).

---

## Faza 3: Analiza danych (EDA) i balansowanie klas

Zanim wytrenujesz model, musisz zrozumieć swoje dane.

**Zadania:**

- Sprawdzenie rozkładu klas. Czy masz 80% zgłoszeń w kategorii „Hasła”, a tylko 2% w „Sprzęt”?
- Mapowanie etykiet tekstowych na liczby (`LabelEncoder`).

**Niuanse — niezbalansowane dane:** Jeśli danych jest za mało lub są mocno przechylone w jedną stronę, wdrożenie technik takich jak **class weights** (nadawanie większej wagi rzadszym kategoriom podczas treningu) w PyTorch.

---

## Faza 4: Tokenizacja i budowa datasetu

Przekształcenie polskiego tekstu na wektory liczbowe.

**Zadania:**

- Załadowanie `DistilBertTokenizer` (lub nowocześniejszego polskiego modelu, np. `allegro/herbert-base-cased`, dla lepszej obsługi języka polskiego).
- Podział zbioru na Training (80%), Validation (10%) i Test (10%).
- Stworzenie klasy dziedziczącej po `torch.utils.data.Dataset`, która poprawnie oddaje `input_ids`, `attention_mask` i `labels`.

**Niuanse:** Obcięcie tekstów dłuższych niż 512 tokenów (truncation), aby uniknąć błędu braku pamięci (OOM).

---

## Faza 5: Fine-tuning modelu

Właściwy proces uczenia sztucznej inteligencji.

**Zadania:**

- Inicjalizacja `DistilBertForSequenceClassification` z odpowiednią liczbą klas wyjściowych.
- Skonfigurowanie parametrów uczenia (`learning_rate`, `batch_size`, `epochs`).
- Uruchomienie pętli treningowej (najlepiej klasa `Trainer` z Hugging Face).

**Niuanse:** Early stopping (zatrzymanie treningu przy przeuczeniu) oraz zapisywanie najlepszego checkpointu modelu.

**Zakres zaakceptowany — reprodukowalność treningu:** Przed treningiem ustawić ziarna: `random`, `numpy`, `torch` (i ewentualnie `transformers`), tak aby powtórzenie na tych samych danych dawało ten sam przebieg.

**Zakres zaakceptowany — wersjonowanie artefaktów:** Checkpointy w katalogu z **datą lub wersją** w nazwie; przy zapisie najlepszego modelu dołączyć **metadane** (np. hash zbioru treningowego, wersja git / tag), aby wiadomo było, co dokładnie jest wdrożone.

---

## Faza 6: Ewaluacja i tłumaczalność (explainability)

Sprawdzenie, czy model jest mądry, czy tylko głupio zgaduje.

**Zadania:**

- Wyliczenie metryk na zbiorze testowym: F1-Score (macro i micro), Precision, Recall.
- Wygenerowanie macierzy pomyłek (confusion matrix).

**Niuanse — analiza błędów (error analysis):** Zapisanie do osobnego pliku CSV tych zgłoszeń, w których model był w ~99% pewny, a pomylił się całkowicie. Zazwyczaj ujawnia to błędy ludzkie (źle zaklasyfikowane dane w przeszłości przez inżynierów).

**Zakres zaakceptowany — explainability:** Dodatkowo **LIME** lub **SHAP** (albo wizualizacja uwagi warstw, jeśli pasuje do wybranego modelu) dla wybranych przykładów — uzasadnienie predykcji ponad confusion matrix i error analysis.

---

## Faza 7: Budowa mikroserwisu API (backend)

Połączenie modelu AI z resztą systemów firmowych.

**Zadania:**

- Stworzenie serwera w FastAPI.
- Endpoint `POST /predict/` przyjmujący JSON z tematem i opisem.
- Zwracanie odpowiedzi: przewidywana kategoria, priorytet oraz **confidence score** (np. „jestem pewien na 92%, że to problem z siecią”).

**Niuanse — optymalizacja ładowania:** Załadowanie dużego modelu transformera do RAM **tylko raz** przy starcie aplikacji (np. `lifespan` w FastAPI), a nie przy każdym żądaniu.

**Zakres zaakceptowany — jakość API:** Endpoint **`GET /health`** (readiness / liveness); w schemacie Pydantic **limity długości** pól tekstowych (ochrona przed nadużyciem i OOM); rozważyć **prosty rate limiting** dla `POST /predict/`.

**Zakres zaakceptowany — dokumentacja:** Wykorzystać wbudowany **OpenAPI / Swagger UI** w FastAPI oraz krótki opis **kontraktu JSON** (pola wejścia/wyjścia, kody błędów) dla integracji z innymi systemami.

**Zakres zaakceptowany — RODO w logach:** Nie zapisywać w logach pełnego **surowego** tekstu mogącego zawierać dane osobowe; logować wersję **po anonimizacji** albo identyfikator zgłoszenia (hash / ID zewnętrzny), zgodnie z polityką retencji.

**Zakres zaakceptowany — testy:** `pytest` — smoke testy API (np. health + jedna poprawna i jedna błędna próbka JSON) **bez** pełnego treningu w pipeline lokalnym.

---

## Faza 8: Konteneryzacja i wdrożenie (deployment)

Spakowanie aplikacji tak, aby działała na każdym serwerze (np. na uczelni i w firmie).

**Zadania:**

- Dockerfile ograniczający zbędne pliki cache, by obraz był jak najlżejszy.
- `docker-compose.yml` dla łatwego uruchamiania.

**Niuanse — CPU vs GPU:** Dla pojedynczych zapytań na żywo (inferencja) wystarczy zwykle CPU; drogie GPU nie są konieczne wyłącznie do działania gotowego API.

---

## Faza 9: Continuous learning i monitorowanie (poziom PRO)

Coś, o czym zapomina wiele osób na początku — kluczowe w środowisku komercyjnym.

**Niuanse — concept drift:** Systemy IT się zmieniają; model powinien się douczać.

**Zadania:**

- API loguje wszystkie predykcje do bazy danych.
- Jeśli inżynier L2 w helpdesku poprawi kategorię zaproponowaną przez AI, informacja trafia z powrotem do bazy.
- Raz w miesiącu uruchamiany jest skrypt **retreningu** modelu na najnowszych poprawionych danych.

---

## Backlog opcjonalny (niezaakceptowane — 8, 10)

Możesz dodać później, jeśli będzie potrzeba:

- **8 — Baza pod logi predykcji (Faza 9):** Konkretny silnik (np. SQLite na start vs PostgreSQL na produkcję) i prosty schemat tabel (`request_id`, `timestamp`, `predicted_label`, `confidence`, `feedback_label`, `user_id` opcjonalnie).
- **10 — CI/CD (lekki):** GitHub Actions / GitLab CI: lint, testy, build obrazu Dockera — bez pełnego treningu na GPU w pipeline.

---

## Podsumowanie akceptacji

**Włączone do planu (Twoja decyzja: 1, 2, 3, 4, 5, 6, 7, 9):**

| # | Gdzie w planie | Treść |
|---|----------------|--------|
| 1 | Faza 1 + Faza 5 | Przypięte wersje w `requirements.txt`; ziarna `random` / `numpy` / `torch` przed treningiem |
| 2 | Faza 1 | `.env`, `python-dotenv`, ścieżki z konfiguracji |
| 3 | Faza 7 | `/health`, limity długości wejścia, rate limiting |
| 4 | Faza 5 | Wersjonowanie checkpointów + metadane (hash zbioru, wersja git) |
| 5 | Faza 2 + Faza 7 | `pytest`: czyszczenie/anonimizacja + smoke API |
| 6 | Faza 7 | OpenAPI/Swagger + krótki kontrakt JSON |
| 7 | Faza 6 | LIME / SHAP / uwaga (explainability) |
| 9 | Faza 7 | RODO w logach — bez pełnego surowego tekstu z PII |

**Odłożone (backlog):** 8 (schemat bazy pod Fazę 9), 10 (CI/CD).
