# Картка корпусу

Лабораторна робота 10 · «Сховища знань та управління знаннями» · Марчук Богдан, ФЕІ-42с
Тематична область: **аналіз мережевого трафіку** (проєкт Domain Knowledge Hub).
Артефакти: `data/corpus.jsonl`, `data/docs_clean.jsonl`, `data/corpus_stats.json`. Збирається командою
`python src/build_corpus.py --seed 42`.

## 1. Призначення

Корпус для векторного та гібридного пошуку (ЛР 10): порівняння стратегій chunking, моделей embeddings,
BM25 + dense + RRF, reranking та оцінювання на власному золотому наборі. Корпус складається з відкритих
технічних документів і трьох власних навчальних звітів.

## 2. Склад корпусу

Документів: **26**. Фрагментів: **418** (до обмеження 3813).
Мова: англійська 378, українська 40 фрагментів.
Типи: rfc 155, guide 129, attack 39, docs 32, wiki 53, report 10.

| doc_id | Джерело | Мова | Тип | Ліцензія | Статус перевірки ліцензії | Фрагм. до ліміту | Фрагм. у корпусі |
|---|---|---|---|---|---|---|---|
| rfc9293 | RFC 9293: Transmission Control Protocol (TCP) | en | rfc | IETF Trust (TLP) | за загальними відомостями, не перевірено | 195 | 30 |
| rfc768 | RFC 768: User Datagram Protocol | en | rfc | IETF Trust (TLP) | за загальними відомостями, не перевірено | 3 | 3 |
| rfc792 | RFC 792: Internet Control Message Protocol | en | rfc | IETF Trust (TLP) | за загальними відомостями, не перевірено | 16 | 16 |
| rfc4987 | RFC 4987: TCP SYN Flooding Attacks and Common Mitigations | en | rfc | IETF Trust (TLP) | за загальними відомостями, не перевірено | 45 | 30 |
| rfc2827 | RFC 2827 (BCP 38): Network Ingress Filtering | en | rfc | IETF Trust (TLP) | за загальними відомостями, не перевірено | 16 | 16 |
| rfc4949 | RFC 4949: Internet Security Glossary, Version 2 | en | rfc | IETF Trust (TLP) | за загальними відомостями, не перевірено | 714 | 30 |
| rfc7011 | RFC 7011: IPFIX Protocol Specification | en | rfc | IETF Trust (TLP) | за загальними відомостями, не перевірено | 142 | 30 |
| nist_800_94 | NIST SP 800-94: Guide to Intrusion Detection and Prevention Systems (IDPS), February 2007 | en | guide | NIST: «not subject to copyright» | перевірено в джерелі | 386 | 30 |
| nist_800_61 | NIST SP 800-61: Computer Security Incident Handling Guide, January 2004 (архівна редакція, відкликана березні 2008; замінена Rev. 1) | en | guide | NIST: «not subject to copyright» | перевірено в джерелі | 418 | 30 |
| nist_800_41 | NIST SP 800-41: Guidelines on Firewalls and Firewall Policy, January 2002 (архівна редакція, відкликана вересні 2009; замінена Rev. 1) | en | guide | NIST: «not subject to copyright» | перевірено за файлом | 179 | 30 |
| nist_800_92 | NIST SP 800-92: Guide to Computer Security Log Management, September 2006 | en | guide | NIST: «not subject to copyright» | перевірено за файлом | 184 | 30 |
| mitre_t1046 | MITRE ATT&CK T1046: Network Service Discovery | en | attack | MITRE ATT&CK ToU | перевірено в джерелі | 15 | 15 |
| mitre_t1110 | MITRE ATT&CK T1110: Brute Force | en | attack | MITRE ATT&CK ToU | перевірено в джерелі | 7 | 7 |
| mitre_t1498 | MITRE ATT&CK T1498: Network Denial of Service | en | attack | MITRE ATT&CK ToU | перевірено в джерелі | 5 | 5 |
| mitre_t1040 | MITRE ATT&CK T1040: Network Sniffing | en | attack | MITRE ATT&CK ToU | перевірено в джерелі | 12 | 12 |
| suricata_docs | Suricata User Guide (Release 9.0.0-dev, 30.11.2026) | en | docs | CC BY-NC 4.0 (док.), GPLv2 (код) | перевірено за файлом | 1402 | 30 |
| snort_rules | Snort 3 User Manual: Rules | en | docs | GPLv2 (код); ліцензія док. не підтверджена | за загальними відомостями, не перевірено | 2 | 2 |
| cisa_dos | CISA: Understanding Denial-of-Service Attacks (ST04-015, 2021-02-01) | en | guide | CISA policy; не підтверджена | перевірено в джерелі | 9 | 9 |
| wiki_en_syn_flood | Wikipedia (en): SYN flood | en | wiki | CC BY-SA 4.0 | за загальними відомостями, не перевірено | 5 | 5 |
| wiki_en_port_scanner | Wikipedia (en): Port scanner | en | wiki | CC BY-SA 4.0 | за загальними відомостями, не перевірено | 18 | 18 |
| wiki_uk_dos | Вікіпедія (uk): Атака на відмову в обслуговуванні | uk | wiki | CC BY-SA 4.0 | URL припущено, потрібна перевірка | 18 | 18 |
| wiki_uk_ids | Вікіпедія (uk): Система виявлення атак (вторгнень) | uk | wiki | CC BY-SA 4.0 | URL припущено, потрібна перевірка | 8 | 8 |
| wiki_uk_firewall | Вікіпедія (uk): Міжмережевий екран | uk | wiki | CC BY-SA 4.0 | URL припущено, потрібна перевірка | 4 | 4 |
| report_lr1 | Звіт ЛР 1: Ідентифікація понять в тематичній області (Марчук Б.) | uk | report | власна робота | перевірено за файлом | 3 | 3 |
| report_lr3 | Звіт ЛР 3: Табличний опис знань (Марчук Б.) | uk | report | власна робота | перевірено за файлом | 3 | 3 |
| report_lr4 | Звіт ЛР 4: Таксономія понять (Марчук Б.) | uk | report | власна робота | перевірено за файлом | 4 | 4 |

Повний текст ліцензійних умов і `verification` для кожного джерела лежать у `sources.csv`.

### Посилання на джерела

- `rfc9293`: https://www.rfc-editor.org/rfc/rfc9293.txt (звернення 2026-12-01)
- `rfc768`: https://www.rfc-editor.org/rfc/rfc768.txt (звернення 2026-12-01)
- `rfc792`: https://www.rfc-editor.org/rfc/rfc792.txt (звернення 2026-12-01)
- `rfc4987`: https://www.rfc-editor.org/rfc/rfc4987.txt (звернення 2026-12-01)
- `rfc2827`: https://www.rfc-editor.org/rfc/rfc2827.txt (звернення 2026-12-01)
- `rfc4949`: https://www.rfc-editor.org/rfc/rfc4949.txt (звернення 2026-12-01)
- `rfc7011`: https://www.rfc-editor.org/rfc/rfc7011.txt (звернення 2026-12-01)
- `nist_800_94`: https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nistspecialpublication800-94.pdf (звернення 2026-12-01)
- `nist_800_61`: https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nistspecialpublication800-61.pdf (звернення 2026-12-01)
- `nist_800_41`: https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nistspecialpublication800-41.pdf (звернення 2026-12-01)
- `nist_800_92`: https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nistspecialpublication800-92.pdf (звернення 2026-12-01)
- `mitre_t1046`: https://attack.mitre.org/techniques/T1046/ (звернення 2026-12-01)
- `mitre_t1110`: https://attack.mitre.org/techniques/T1110/ (звернення 2026-12-01)
- `mitre_t1498`: https://attack.mitre.org/techniques/T1498/ (звернення 2026-12-01)
- `mitre_t1040`: https://attack.mitre.org/techniques/T1040/ (звернення 2026-12-01)
- `suricata_docs`: https://docs.suricata.io/en/latest/ (звернення 2026-12-01)
- `snort_rules`: https://snort.org/downloads/snortplus/snort_user.html (звернення 2026-12-01)
- `cisa_dos`: https://www.cisa.gov/tips/ST04-015 (звернення 2026-12-01)
- `wiki_en_syn_flood`: https://en.wikipedia.org/wiki/SYN_flood (звернення 2026-12-01)
- `wiki_en_port_scanner`: https://en.wikipedia.org/wiki/Port_scanner (звернення 2026-12-01)
- `wiki_uk_dos`: https://uk.wikipedia.org/wiki/Атака_на_відмову_в_обслуговуванні (звернення 2026-12-01)
- `wiki_uk_ids`: https://uk.wikipedia.org/wiki/Система_виявлення_вторгнень (звернення 2026-12-01)
- `wiki_uk_firewall`: https://uk.wikipedia.org/wiki/Міжмережевий_екран (звернення 2026-12-01)
- `report_lr1`: local://Марчук_ФЕІ-42_Звіт_1.pdf (звернення 2026-12-01)
- `report_lr3`: local://Марчук_ФЕІ-42_Звіт_3.pdf (звернення 2026-12-01)
- `report_lr4`: local://Марчук_ФЕІ-42_Звіт_4.pdf (звернення 2026-12-01)

## 3. Метадані фрагмента

| Поле | Зміст |
|---|---|
| `chunk_id` | `<doc_id>-<номер>` |
| `doc_id`, `title` | ідентифікатор і назва документа |
| `section` | заголовок розділу (визначається евристично) |
| `type` | rfc, guide, attack, docs, wiki, report |
| `date` | дата публікації документа (де відома), інакше дата звернення |
| `sensitivity` | public, internal, restricted (розділ 6) |
| `source_url` | посилання на джерело |
| `language` | en або uk |
| `text` | очищений текст фрагмента |

## 4. Правила очищення

Очищення виконує функція `clean_text` та `split_sections` у `src/build_corpus.py`.

| Правило | Що робиться |
|---|---|
| R1 | Шапка «Archived NIST…» (до першого form feed) відкидається; у звітах відкидається титульна сторінка (усе до «Мета:») |
| R2 | Символи form feed замінюються порожнім рядком |
| R3 | Видаляються маркери цитат `[1]`, `[4][2]`, `[edit]`, `[джерело?]` |
| R4 | Колонтитули RFC (`[Page N]`, шапка `RFC NNN … дата`, `Standards Track … Page N`) видаляються |
| R5 | Рядки змісту з крапковими лідерами видаляються |
| R6 | Рядки, що є лише номером сторінки, видаляються |
| R7 | Короткі рядки, що повторюються ≥ 8 разів (running headers), видаляються (для rfc, guide, docs) |
| R8 | Службові розділи (References, Authors' Addresses, Acknowledgements, Index, Abstract, Status of This Memo тощо) відкидаються |
| R9 | Абзаци коротші за 40 символів або з часткою літер < 50% (ASCII-схеми, уламки таблиць) відкидаються |

Жорсткі правила R4-R7 застосовуються до типів rfc, guide та docs; для вікі, MITRE та звітів діють R1-R3, R8, R9.

## 5. Нарізання на фрагменти (базова версія)

Нарізання по розділах і абзацах до цільового розміру 1100 символів (максимум 1800), хвіст коротший за
250 символів приєднується до попереднього фрагмента, фрагменти коротші за 120 символів відкидаються.
Середній розмір фрагмента: 807 символів (мін. 120, макс. 1944).

**Ліміт на документ.** Не більше 30 фрагментів на документ. Довгі документи (Suricata, RFC 4949,
NIST, RFC 9293, RFC 7011) без ліміту утворили б понад 1402 фрагментів в одному
документі й домінували б над корпусом. Для документів понад ліміт береться **рівномірна вибірка по всьому
тексту** (детермінована, без випадковості), тому охоплення документа збережене.
Альтернативні стратегії chunking (фіксований розмір з overlap, за структурою, ієрархічна) буде реалізовано
в Результаті 2 на основі `docs_clean.jsonl`.

## 6. Рівні `sensitivity`

| Рівень | Критерій | Кількість |
|---|---|---|
| `public` | відкриті документи (RFC, NIST, MITRE, CISA, вікі, документація) | 398 |
| `internal` | власні навчальні звіти (ЛР 1, 3, 4) | 10 |
| `restricted` | фрагмент містить приватну IPv4-адресу (RFC 1918), MAC-адресу, змінну `HOME_NET` або згадку «private address/network», «internal network» | 10 |

**Важливе уточнення.** Корпус складається з публічних матеріалів, тож `restricted` тут **демонстраційна
розмітка**: вона імітує фрагменти про внутрішню адресацію мережі, щоб перевірити pre-filter за
`sensitivity` у Результаті 4. До обмеження таких фрагментів було 162, у корпус потрапило 10
через ліміт на документ. Реальних конфіденційних даних у корпусі немає.

## 7. Відомі прогалини та обмеження

- **Мало україномовних текстів.** Лише 40 фрагментів (10%): три статті Вікіпедії та три власні звіти. Висновки про
  cross-lingual пошук слід формулювати обережно.
- **Архівні редакції NIST.** SP 800-61 (січень 2004, відкликана 2008) і SP 800-41 (січень 2002, відкликана 2009)
  є застарілими, а не поточними редакціями.
- **Версія документації Suricata.** Це `9.0.0-dev` від 30.11.2026, а не стабільний реліз.
- **Ліцензії, не підтверджені на сторінці джерела:** Snort (документація), CISA. Для RFC та англомовної
  Вікіпедії умови наведено за загальними відомостями, не перевірено.
- **Ліцензія Suricata CC BY-NC 4.0** є некомерційною: використання допустиме лише в навчальних цілях.
- **Три статті uk-Вікіпедії:** URL складено за назвою статті, треба перевірити (`TODO`). Дату редакції статей Вікіпедії
  не зафіксовано (`TODO`).
- **Заголовки розділів** у вікі-статей і MITRE визначаються евристично й можуть бути неточними.
- **Втрата структури при очищенні:** таблиці й діаграми RFC та рисунки зі звітів не збережено (див. R9).
- **Перекіс типів:** rfc та guide дають 68% фрагментів, власних і вікі-текстів значно менше.
- **Корпус невеликий** (418 фрагментів), тому метрики пошуку матимуть помітну дисперсію.

## 8. Відтворюваність

- Python 3.9+, лише стандартна бібліотека.
- Вхід: `data/raw/*.txt` і `data/raw/sources.csv`.
- Команда: `python src/build_corpus.py --seed 42` (вибірка детермінована, seed записується в статистику).
- Вихід має збігатися з `data/corpus_stats.json`: 26 документів, 418 фрагментів.

## 9. Використання генеративного ШІ

Скрипт `src/build_corpus.py`, шаблон `sources.csv` та перелік джерел було підготовлено за допомогою Claude (Anthropic).
Перевірка: власний запуск на реальних файлах, перегляд вибірки фрагментів, звірка URL та ліцензій із джерелами.
Докладно: `llm_log/llm_log.csv`.
