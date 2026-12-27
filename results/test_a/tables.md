
### Batch size, MiniLM, texts per second

| | short | medium | long |
|---|---|---|---|
| 14procs_14cores / fp32 / batch  1 |  |  | 44 (44-44, n=1) |
| 14procs_14cores / fp32 / batch  4 |  | 145 (145-145, n=1) | 40 (40-40, n=1) |
| 14procs_14cores / fp32 / batch  8 | 718 (718-718, n=1) |  |  |
| 14procs_14cores / fp32 / batch 16 |  | 128 (128-128, n=1) |  |
| 14procs_14cores / fp32 / batch 32 | 720 (720-720, n=1) |  |  |
| 14procs_14cores / int8 / batch  1 |  |  | 78 (78-78, n=1) |
| 14procs_14cores / int8 / batch  4 |  | 305 (305-305, n=1) | 64 (64-64, n=1) |
| 14procs_14cores / int8 / batch  8 | 1,856 (1,856-1,856, n=1) |  |  |
| 14procs_14cores / int8 / batch 16 |  | 260 (260-260, n=1) |  |
| 14procs_14cores / int8 / batch 32 | 1,787 (1,787-1,787, n=1) |  |  |
| 1thread_Pcore / fp32 / batch  1 | 90 (90-90, n=1) | 19.99 (19.99-19.99, n=1) | 6.70 (6.70-6.70, n=1) |
| 1thread_Pcore / fp32 / batch  2 |  |  | 6.63 (6.63-6.63, n=1) |
| 1thread_Pcore / fp32 / batch  4 | 110 (110-110, n=1) | 23 (23-23, n=1) | 5.71 (5.71-5.71, n=1) |
| 1thread_Pcore / fp32 / batch  8 | 117 (117-117, n=1) | 21 (21-21, n=1) | 5.17 (5.17-5.17, n=1) |
| 1thread_Pcore / fp32 / batch 16 | 124 (124-124, n=1) | 18.80 (18.80-18.80, n=1) |  |
| 1thread_Pcore / fp32 / batch 32 | 119 (119-119, n=1) | 15.03 (15.03-15.03, n=1) | 4.03 (4.03-4.03, n=1) |
| 1thread_Pcore / fp32 / batch 64 | 119 (119-119, n=1) |  |  |
| 1thread_Pcore / int8 / batch  1 | 219 (219-219, n=1) | 45 (45-45, n=1) | 14.39 (14.39-14.39, n=1) |
| 1thread_Pcore / int8 / batch  2 |  |  | 14.15 (14.15-14.15, n=1) |
| 1thread_Pcore / int8 / batch  4 | 255 (255-255, n=1) | 49 (49-49, n=1) | 12.75 (12.75-12.75, n=1) |
| 1thread_Pcore / int8 / batch  8 | 256 (256-256, n=1) | 54 (54-54, n=1) | 10.74 (10.74-10.74, n=1) |
| 1thread_Pcore / int8 / batch 16 | 281 (281-281, n=1) | 48 (48-48, n=1) |  |
| 1thread_Pcore / int8 / batch 32 | 273 (273-273, n=1) | 42 (42-42, n=1) |  |
| 1thread_Pcore / int8 / batch 64 | 276 (276-276, n=1) |  |  |

### Final runs, texts (or pairs) per second

| | short | medium | long |
|---|---|---|---|
| granite-embedding-97m-multilingual-r2 / fp32 / 22procs_all22 / batch 16 | 465 (464-466, n=2) |  |  |
| granite-embedding-97m-multilingual-r2 / int8 / 22procs_all22 / batch 16 | 1,163 (1,157-1,169, n=2) |  |  |
| multilingual-reranker-small / fp32 / 22procs_all22 / batch 8 |  | 49 (49-49, n=2) |  |
| multilingual-reranker-small / int8 / 22procs_all22 / batch 8 |  | 94 (94-94, n=2) |  |
| paraphrase-multilingual-MiniLM-L12-v2 / fp32 / 22procs_all22 / batch 16 | 613 (611-616, n=2) |  |  |
| paraphrase-multilingual-MiniLM-L12-v2 / int8 / 14procs_14cores / batch 16 | 1,716 (1,713-1,719, n=2) |  |  |
| paraphrase-multilingual-MiniLM-L12-v2 / int8 / 1session_all22 / batch 16 | 443 (439-446, n=2) |  |  |
| paraphrase-multilingual-MiniLM-L12-v2 / int8 / 22procs_all22 / batch 1 | 1,653 (1,607-1,692, n=3) |  | 72 (71-73, n=2) |
| paraphrase-multilingual-MiniLM-L12-v2 / int8 / 22procs_all22 / batch 16 | 1,724 (1,707-1,741, n=2) |  |  |
| paraphrase-multilingual-MiniLM-L12-v2 / int8 / 22procs_all22 / batch 8 |  | 261 (261-261, n=2) |  |

### Final runs, tokens per second

| | short | medium | long |
|---|---|---|---|
| granite-embedding-97m-multilingual-r2 / fp32 / 22procs_all22 / batch 16 | 11,491 (11,443-11,539, n=2) |  |  |
| granite-embedding-97m-multilingual-r2 / int8 / 22procs_all22 / batch 16 | 29,006 (28,879-29,133, n=2) |  |  |
| multilingual-reranker-small / fp32 / 22procs_all22 / batch 8 |  | 7,029 (7,009-7,049, n=2) |  |
| multilingual-reranker-small / int8 / 22procs_all22 / batch 8 |  | 13,905 (13,860-13,950, n=2) |  |
| paraphrase-multilingual-MiniLM-L12-v2 / fp32 / 22procs_all22 / batch 16 | 14,506 (14,454-14,557, n=2) |  |  |
| paraphrase-multilingual-MiniLM-L12-v2 / int8 / 14procs_14cores / batch 16 | 41,398 (41,332-41,463, n=2) |  |  |
| paraphrase-multilingual-MiniLM-L12-v2 / int8 / 1session_all22 / batch 16 | 10,628 (10,521-10,735, n=2) |  |  |
| paraphrase-multilingual-MiniLM-L12-v2 / int8 / 22procs_all22 / batch 1 | 39,308 (38,208-40,240, n=3) |  | 24,186 (23,806-24,565, n=2) |
| paraphrase-multilingual-MiniLM-L12-v2 / int8 / 22procs_all22 / batch 16 | 41,070 (40,692-41,449, n=2) |  |  |
| paraphrase-multilingual-MiniLM-L12-v2 / int8 / 22procs_all22 / batch 8 |  | 31,508 (31,495-31,521, n=2) |  |

### Sustained runs, 65 s

| run | whole run | first 10 s | last 30 s | MHz first / last | max C |
|---|---|---|---|---|---|
| paraphrase-multilingual-MiniLM-L12-v2 / int8 / short / 22procs_all22 | 1,724 (1,707-1,741, n=2) | 1,876 (1,810-1,941, n=2) | 1,682 (1,673-1,690, n=2) | 2940 / 2558 | 101 |
| paraphrase-multilingual-MiniLM-L12-v2 / fp32 / short / 22procs_all22 | 613 (611-616, n=2) | 653 (649-657, n=2) | 609 (606-612, n=2) | 2676 / 2492 | 101 |

### Static models and tokenizing alone, texts per second

| | short |
|---|---|
| python_e2e / potion-multilingual-128M / 1thread_Pcore | 35,083 (34,778-35,387, n=2) |
| python_e2e / potion-multilingual-128M / 22threads_all22 | 361,103 (360,924-361,281, n=2) |
| static_v3 / potion-multilingual-128M / 1thread_Pcore | 1,163,886 (1,153,001-1,174,770, n=2) |
| static_v3 / potion-multilingual-128M / 22threads_all22 | 7,894,694 (7,873,337-7,916,052, n=2) |
| tokenize / potion-multilingual-128M / 1thread_Pcore | 30,344 (30,309-30,378, n=2) |
| tokenize / potion-multilingual-128M / 22threads_all22 | 214,315 (212,169-216,461, n=2) |

### GLiNER2 and GLiClass, texts per second

| | short |
|---|---|
| gliclass-x-base / classify5 / 14threads_14cores / batch 8 | 26 (23-27, n=4) |
| gliclass-x-base / classify5 / 1thread_Pcore / batch 8 | 9.68 (9.56-9.80, n=2) |
| gliner2-multi-v1 / classify5 / 14threads_14cores / batch 8 | 25 (24-27, n=4) |
| gliner2-multi-v1 / classify5 / 1thread_Pcore / batch 8 | 8.33 (8.28-8.37, n=2) |
| gliner2-multi-v1 / extract5 / 14threads_14cores / batch 8 | 24 (23-27, n=4) |
| gliner2-multi-v1 / extract5 / 1thread_Pcore / batch 8 | 8.14 (8.06-8.22, n=2) |

### Memory, MiniLM, MB

| form | processes | RSS each | private each | shared each | total (PSS) |
|---|---|---|---|---|---|
| fp32 one file | 1 | 565 | 559 | 7 | 561 |
| fp32 one file | 4 | 554 | 532 | 23 | 2146 |
| fp32 external data | 1 | 230 | 223 | 7 | 225 |
| fp32 external data | 4 | 234 | 145 | 89 | 677 |
| fp32 external data, no prepacking | 1 | 230 | 222 | 8 | 225 |
| fp32 external data, no prepacking | 4 | 231 | 63 | 168 | 433 |
| fp32 ORT format, mmap | 1 | 310 | 303 | 7 | 305 |
| fp32 ORT format, mmap | 4 | 307 | 144 | 163 | 754 |
| fp32 ORT format, mmap, no prepacking | 1 | 229 | 222 | 7 | 224 |
| fp32 ORT format, mmap, no prepacking | 4 | 224 | 64 | 160 | 430 |
| int8 one file | 1 | 207 | 201 | 7 | 203 |
| int8 one file | 4 | 198 | 175 | 23 | 721 |
| int8 external data | 1 | 145 | 138 | 7 | 140 |
| int8 external data | 4 | 142 | 70 | 72 | 360 |
| int8 external data, no prepacking | 1 | 145 | 138 | 8 | 140 |
| int8 external data, no prepacking | 4 | 141 | 50 | 91 | 295 |
| int8 ORT format, mmap | 1 | 162 | 155 | 7 | 157 |
| int8 ORT format, mmap | 4 | 158 | 68 | 90 | 367 |
| int8 ORT format, mmap, no prepacking | 1 | 139 | 132 | 7 | 134 |
| int8 ORT format, mmap, no prepacking | 4 | 135 | 48 | 87 | 285 |
