# Báo cáo Lab Day 17 — Agent Knowledge Base

**Họ tên:** Mai Văn Thành · **MSSV:** 2A202603696 · **Provider / model:** `LLM_PROVIDER=openai`, `MODEL_STRONG=gpt-4o-mini`, `MODEL_FAST=gpt-4o-mini` (0,15 / 0,60 USD cho 1M token vào / ra)

> Ban đầu chạy bằng Groq (gpt-oss) nhưng gói miễn phí giới hạn 200K token/ngày nên không chạy hết; toàn bộ Part 3–7 được chạy lại từ đầu bằng `gpt-4o-mini`.

## 0. Đọc repo

1. **Công bằng:** mọi hệ thống dùng chung `generate()` (cùng prompt, model, `max_tokens`), cùng 25 câu và cùng judge, chỉ khác cách lấy ngữ cảnh. `run_one()` reset bộ đếm trước và sau hệ thống rồi mới gọi judge, nên token judge không bị tính. `Usage` là `threading.local`; trong `llm.imap`, thread con `_merge()` token của nó (có khoá) **vào bộ đếm của thread cha**. Cache hit vẫn cộng token và độ trễ gốc.
2. **Metadata:** `title`, `section`, `prev/next`, `links`, `symbols`. `section` dùng cho thống kê và near-duplicate (4b); `next` thành `NEXT`, `links` thành `LINKS_TO` và tool `follow_links`; `symbols` thành node `sym:` với `MENTIONS`/`MEMBER_OF` và seed GraphRAG.
3. **Loại câu:** single_hop 13, multi_hop 4, cross_component 3, aggregation 2, unanswerable 2, conflict 1. Dự đoán: flat thua ở multi_hop / cross_component / conflict. Kết quả mục 7: **sai**, flat đạt 100% ở multi_hop và cross_component.

## 1. Khám phá corpus

**110 trang**, khoảng 444K ký tự: timeline-js 24, timeline-react 21, examples 13, features 12, installing 10, basics 8, best-practices 7, integrations 6, about 5, graph-nexus 3, site 1.

- **Dài nhất:** `timeline-js-api` (41.246 ký tự), `timeline-react-api` (34.757), `graph-nexus-api` (19.027). **Ngắn nhất:** `examples-teammessages` (105), `examples-projecttimeline` (119).
- **Gần trùng** (Jaccard shingle 5 từ ≥ 0,5): 17 cặp, 16 cặp khác section, toàn bộ là `timeline-js-*` ↔ `timeline-react-*` (cao nhất `handling-time` 0,98).
- **Top symbol:** `Chart.load` 12 trang, `Chart.layout` 10, `Chart.foreground` 8; tổng 266 symbol, chỉ 34/110 trang có `symbols`.
- **Rải nhiều trang:** "map mode" 16 trang, "pdf" 12, "webgl" 12.

**Nhận xét:** trùng lặp JS/React làm top-k bị chiếm bởi nội dung lặp; thông tin như "map mode" rải trên 16 trang nên câu như q10 cần ghép nhiều trang; có mâu thuẫn PDF thật giữa `features-pdf-export` ("nothing extra to install") và `about-security` ("requires importing PDFKit"); độ dài trang chênh từ 105 đến 41K ký tự nên chunk cố định khó phù hợp mọi trang.

## 2. Chunking, BM25, flat RAG

Trên 23 câu có gold (BM25 top-6), **đủ gold: `heading` 20/23 (87%) so với `fixed` 19/23 (83%)**; cả hai có ≥ 1 gold ở 23/23. Ví dụ:

| Câu | `fixed` | `heading` |
|---|---|---|
| q01 (WebGL support) | ✅ | ✅ |
| q11 (PDF cần thư viện?) | ⚠️ thiếu `features-pdf-export` | ✅ |
| q13 (Timeline 2.0) | ✅ (bản sao react xếp hạng 1) | ✅ (gold hạng 1) |
| q09, q10 (combos/3D + map mode) | ⚠️ thiếu 1 trang | ⚠️ thiếu 1 trang |
| q18 (API deprecated) | ⚠️ thiếu `installing-upgrading` | ⚠️ như fixed |

Số chunk: fixed 499 (trung vị 1.200 ký tự), heading 798 (trung vị 393). Chênh 1 câu (q11) là quá nhỏ để kết luận; cả hai cùng thiếu ở các câu nhiều trang (q09, q10, q18).

- **Breadcrumb** (`Title > H2 > H3`) gắn tên mục cha vào mọi chunk con, nên chunk có câu kiểu "it needs none" vẫn khớp BM25 với "PDF export"; đây là lý do heading thắng ở q11.
- **Tokenizer** hạ chữ thường và tách camelCase/dấu chấm: `GraphNexus.webGLSupport()` cho ra `graphnexus.webglsupport`, `webglsupport`, `web`, `gl`, `support`, nên câu hỏi "WebGL support" khớp tên API.

## 3. Agentic loop

Judge `gpt-4o-mini`, `max_steps=4`, 25 câu: 19 câu dừng ở bước 1, 6 câu ở bước 2; judge chọn 19 lần `answer`, 12 lần `search`, **0 lần `open_page`/`follow_links`**.

| Câu | Chuỗi hành động | Dừng vì |
|---|---|---|
| q01 | `answer` | (1) đủ: top-4 đã có `integrations-webgl` |
| q12 | `search("fonts used in PDF export")` (+2 chunk) → `answer` | (1) đủ sau 1 search |
| q13 | `search("Nexus Timeline 2.0 closed groups replacement")` (+2) → lặp **đúng query đó** (+0) | (2) kẹt, generate với `sufficient=False` |
| q24 (unanswerable) | `search("…license cost")` (+3) → `search("…license pricing")` (+0) | (2) kẹt; từ chối đúng |

Judge dừng sớm và hay lặp query (q02, q13) dù prompt có lịch sử, nên điều kiện "kẹt" là thứ chặn lãng phí. Ở q11 judge cho là đủ khi top-4 chỉ có phía "cần PDFKit", nên câu trả lời chọn một phía. **Chi phí:** 2,2 lời gọi/câu, 1.848 / 101 token, 0,00034 USD, 3,3 s so với flat 1 lời gọi, 1.000 / 65 token, 0,00019 USD, 1,6 s (khoảng 1,8 lần), đổi lấy +4 điểm accuracy chưa có ý nghĩa thống kê.

## 4. Compiled wiki

110 trang được ghi chú (955 fact, tối đa 10 fact/trang), 16 trang gần trùng bị loại, 22 bài chủ đề có trích `[slug]`, 13 dòng `CONFLICT`. **Chi phí index: 132 lời gọi, 186.246 / 30.377 token, 0,0462 USD.**

- **Mâu thuẫn PDF tìm được** (`dependencies-security.md`): *"CONFLICT: PDF export is built into Nexus and requires no additional dependencies [graph-nexus-features-pdf-export] vs PDF export requires importing PDFKit and optionally SVG-to-PDFKit as third-party plugins [graph-nexus-about-security]."* **Đối chiếu trang gốc: đúng.** `features-pdf-export.md` dòng 20: *"The PDF writer is built into Nexus, so there is nothing extra to install"*; `about-security.md` dòng 27: *"Using PDF chart export requires importing PDFKit…"*; thêm `third-party-libraries.md` dòng 25 và `installing-upgrading.md` dòng 74.
- **9/13 dòng là báo nhầm:** hai fact khác nhau chứ không trái nhau, ví dụ *"`chart.load()` deletes existing data vs `chart.load()` returns a Promise"*; một dòng trích hai câu của cùng một trang; một dòng trích slug bịa `graph-nexus-integrating-third-party-libraries`.

## 5. Knowledge graph

**1.210 node, 4.553 cạnh.** Node: Symbol 266, Page 110, Section 11, Object 11, cùng 812 thực thể LLM (Value 245, Feature 154, Option 131, Method 96, Library 76, Component 68, Event 30, Mode 12).

| Lớp | Cạnh | Quan hệ |
|---|---:|---|
| deterministic | 1.242 | MENTIONS 434, LINKS_TO 347, MEMBER_OF 256, IN_SECTION 110, NEXT 95 |
| llm | 1.006 | CONFIGURED_BY 375, REQUIRES 164, DEFAULT_IS 150, PART_OF 143, ALTERNATIVE_TO 70, INCOMPATIBLE_WITH 44, IGNORES 34, REPLACED_BY 26 |
| derived | 2.305 | MENTIONED_IN 1.351, RELATED 954 |

Chi phí lớp LLM: 110 lời gọi, 116.859 / 60.893 token, 0,0541 USD. LLM trả về 1.039 triple: **loại 0,8% vì sai ontology** (8), **2,2% vì sai evidence** (23, chủ yếu trích dẫn một từ như `"Lens."`), 2 trùng; giữ 1.006.

- **Hữu ích:** (1) `3D view -[INCOMPATIBLE_WITH]-> Map mode` *"Map mode is always 2D: `view3d` is ignored while a map is shown"* (giải q10); (2) `PDF export -[REQUIRES]-> PDFKit` [third-party-libraries]; (3) `map mode -[REQUIRES]-> Leaflet.js` *"you need to load Leaflet.js into the page before showing the map"*.
- **Sai lọt lưới:** `GraphNexus.mode -[INCOMPATIBLE_WITH]-> PDF export`, evidence *"You can also use an existing app, but your architecture may require you to make some changes."* Câu này có thật trong trang nên `evidence_ok` cho qua; bộ lọc chỉ kiểm tra trích dẫn **tồn tại**, không kiểm tra nó **hỗ trợ** quan hệ.

## 6. GraphRAG

- **q11:** seed `ent:pdf export`, `ent:nexus` và 3 trang BM25; subgraph có 284 node, 59 trang, **chứa cả 3 trang gold**; 6 trang được gắn đoạn văn có `features-pdf-export`, `about-security`, `third-party-libraries`. Top-6 của flat cũng có đủ 3 trang gold. Nhưng các fact xếp đầu của graph nghiêng về phía "cần dependency" (cộng triple sai ở trên), và cả flat lẫn graph đều trả lời "requires PDFKit", không nêu mâu thuẫn (0,5 điểm).
- **Bỏ hub cut-off** (55 node bậc > 40, ví dụ `api-signatures` 211, `site` 116): subgraph q11 tăng từ 284 lên 524 node, q10 từ 302 lên 840 node. Câu trả lời **không đổi** vì `textualize` chỉ giữ top 40 fact và 6 trang; cut-off ở đây chủ yếu tiết kiệm thời gian duyệt.

## 7. Benchmark

25 câu, generator = judge = `gpt-4o-mini`, 0 lỗi (`out/benchmark.md`):

| system | accuracy | recall | latency (s) | calls | tokens in / out | cost / q (USD) |
|---|---|---|---|---|---|---|
| closed_book | 24% | 0% | 2.63 | 1.0 | 52 / 73 | 0.0001 |
| flat | 88% | 93% | 1.61 | 1.0 | 1000 / 65 | 0.0002 |
| agentic | **92%** | 92% | 3.28 | 2.2 | 1848 / 101 | 0.0003 |
| wiki | 32% | 83% | 1.41 | 1.0 | 994 / 22 | 0.0002 |
| graph | 78% | 89% | 1.52 | 1.0 | 2431 / 50 | 0.0004 |
| hybrid | 82% | 98% | 1.77 | 1.0 | 2530 / 53 | 0.0004 |

| type | flat | agentic | wiki | graph | hybrid |
|---|---|---|---|---|---|
| single_hop (13) | 88% | **92%** | 27% | 85% | **92%** |
| multi_hop (4) | **100%** | **100%** | 50% | 75% | 88% |
| cross_component (3) | **100%** | **100%** | 0% | 67% | 67% |
| aggregation (2) | 50% | **75%** | 0% | 50% | 25% |
| conflict (1) | 50% | 50% | 50% | 50% | 50% |
| unanswerable (2) | 100% | 100% | 100% | 100% | 100% |

**Sửa judge:** lần chạy đầu judge cho 0,5–1 điểm cho **17 câu trả lời chỉ gồm câu từ chối** trên câu có đáp án (wiki khi đó 78%, graph 90%). Tôi thêm vào `judge()` quy tắc: câu có đáp án mà chỉ trả lời "The documentation does not cover this." thì 0 điểm. Sau đó chạy lại từ cache (câu trả lời không đổi). Bảng trên là kết quả sau khi sửa.

1. **Thắng theo loại:** agentic/hybrid ở single_hop. Ví dụ q13: graph/hybrid liệt kê đủ 4 API bị xoá nên được 1 điểm, flat chỉ 0,5. Flat/agentic thắng ở multi_hop/cross_component vì câu "nối" thường nằm sẵn trên một trang (q10: *"`view3d` is ignored while a map is shown"* trên `features-3d-view`). Agentic thắng aggregation (q21). Conflict (q11): không hệ thống nào nêu mâu thuẫn. **Không đạt bonus:** trên nhóm multi_hop + cross_component + conflict, flat 94% so với graph 69% và hybrid 75%.
2. **Recall và accuracy:** điểm trung bình là 0,76 khi recall = 1, 0,62 khi recall một phần, 0,13 khi recall = 0. Recall là điều kiện cần, không đủ. **Wiki: recall 83% nhưng accuracy 32%**, vì recall chỉ đếm slug được trích, còn chi tiết bị mất khi nén (`GraphNexus.mode("canvas")`, đáp án q02, không có trong trang wiki nào). Graph q19 có recall = 1 mà 0 điểm: trang `installing-upgrading` chỉ là nguồn của một fact và xếp thứ 7 (ngoài `MAX_PAGES=6`), nên đoạn văn không được đưa vào. Recall của graph vì thế hơi bị thổi phồng.
3. **Hoà vốn:** N = chi phí index / (cost/q của flat − cost/q của hệ thống). Wiki: 0,0462 / (0,000190 − 0,000164) ≈ **1.750 câu**, nhưng phần tiết kiệm chỉ đến từ output ngắn do hay từ chối, và accuracy 32% nên không bao giờ hoà vốn về chất lượng. Graph/hybrid đắt hơn flat mỗi câu (0,00039–0,00041 USD) nên **không bao giờ hoà vốn**.
4. **Kiểm tra tay 5 câu: đồng ý 3/5.** Bất đồng ở flat q01 (đúng `webGLSupport()`, judge 0,5) và flat q21 (đủ 17 ngôn ngữ đúng, judge 0,5 vì "quá 5"). Đồng ý ở graph q13 (1), agentic q11 (0,5), wiki q19 (0). Thiên lệch quan sát được: judge tin lời từ chối, phạt câu đầy đủ hơn đáp án; cùng model với generator nên có thể tự ưu tiên văn phong của mình.
5. **Bootstrap (1.000 lần, KTC 95%):** agentic − flat +4 [−4; +12]; graph − flat −10 [−26; +4]; hybrid − flat −6 [−18; +4]; wiki − flat −56 [−74; −38]; flat − closed_book +64 [+52; +76]. Chỉ "có retrieval > closed-book" và "wiki < flat" là có ý nghĩa.

**Giới hạn:** 25 câu (chỉ 1 câu conflict), chạy một lần (closed_book q03 cho ra câu trả lời khác giữa hai lần), judge cùng model với generator và phải vá thủ công, strong = fast nên không đo được lợi ích của model mạnh hơn, giá là giá niêm yết chứ không phải hoá đơn.

## 8. Khuyến nghị

> *"Với một bộ tài liệu SDK thật của công ty, tôi sẽ chọn **flat RAG (heading chunking) làm mặc định, kèm vòng agentic có điều kiện dừng 'kẹt'**, vì flat đạt 88% với chi phí và độ trễ thấp nhất (0,00019 USD, 1,6 s/câu), còn agentic thêm +4 điểm với khoảng 1,8 lần chi phí."*

Graph/hybrid không vượt flat (KTC chứa 0) mà mỗi câu đắt gấp đôi, nên chỉ giữ làm công cụ tra quan hệ `REQUIRES`/`INCOMPATIBLE_WITH`. Wiki không nên dùng để trả lời (32%), nhưng bước lint là phần duy nhất tìm ra mâu thuẫn PDF thật, nên đáng chạy định kỳ như công cụ QA tài liệu. Cuối cùng, luôn kiểm tra tay judge: một lỗi judge từng làm wiki trông như đạt 78%.
