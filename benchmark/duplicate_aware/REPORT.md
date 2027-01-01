# Phase 5 evaluation and final testing

Run on the local Intel Core i7-1165G7, 4 cores and 8 logical processors, Windows, Python 3.12.4, FAISS CPU 1.16.1. All external product searches used mocks. The benchmark used existing normalized catalogue vectors. No production artifacts were built or replaced.

## Findings

CLIP led on category retrieval and exact agreement with known color labels. Its higher scores do not establish a preference for its visual recommendations. HNSW was substantially faster for unrestricted search. Automatic detection still dominates CPU time. The extra images exposed false product groups and a split pair of shoes. This is suitable for a local demonstration with known limitations. Independent relevance review, annotated detection validation and deployment testing remain outstanding.

## Duplicate-aware evaluation

The original seed-42, within-category split reserved about one fifth of each class, kept singletons in the gallery and separated product IDs. The original 35,546 gallery and 8,888 query IDs, historical results and full 44,434-product production catalogue remain in place. Replaying the seeded split reproduced the original IDs. The evaluator applies the following corrections only in memory.

* Check that disjoint IDs cover the metadata and vector mappings. Group equal-length files by SHA-256 of the original bytes. Unique sizes cannot have byte-identical copies.
* There were 651 repeated-photo groups with 778 excess records. Of these, 225 groups crossed the split and contained **233 test records**. The other excess records comprised 528 additional gallery copies and 17 extra copies among test-only groups.
* Prefer the gallery, then the lexicographically first product ID in the retained split. Exclude each photo with conflicting category or color labels entirely. There were 7 category conflicts and 43 color conflicts, with 4 in common. This removes another 46 representatives. No labels were inferred to resolve conflicts.
* Both models used **34,972 gallery photos and 8,638 queries**. All queries had positive gallery support. 136 of 142 categories occurred as queries. The six absent classes have zero actual rows. A second independent pass hashed all 44,434 files, found 43,656 distinct byte sequences and reproduced both retained ID sets exactly. No test photo remained in the gallery. Identity checks cover exact file bytes only. Re-encodings, related variants and shared product families may still overlap. Removing ambiguous labels changes the evaluated population.

## Unrestricted vector benchmark

Temporary gallery-only IndexFlatIP and IndexHNSWFlat indexes used L2-normalized float32 embeddings. HNSW used M 32, efConstruction 200 and efSearch 64. One warmup per index preceded each model's 8,638 single-query searches. Each query ran Flat then HNSW. Timings cover the search call and lightweight result capture only. HNSW construction with multiple threads and variable CPU load can change results slightly.

| Model | Index | Top-1 category | P@5 | R@5 | ANN R@5 | Known color agreement | Mean ms | P95 ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| ResNet50 | Flat | 85.008% | 80.764% | 1.070% | Reference | 12,321/34,786 (35.42%) | 24.7577 | 32.3741 |
| ResNet50 | HNSW | 84.939% | 80.741% | 1.067% | 99.905% | 12,318/34,783 (35.41%) | 0.6304 | 0.9538 |
| CLIP | Flat | 86.826% | 82.848% | 1.090% | Reference | 15,507/34,828 (44.52%) | 2.2522 | 2.9010 |
| CLIP | HNSW | 86.849% | 82.850% | 1.085% | 99.859% | 15,514/34,832 (44.54%) | 0.3444 | 0.4772 |

| Model | Dimensions | Production Flat MiB | Production HNSW MiB | Gallery HNSW speedup |
|---|---:|---:|---:|---:|
| ResNet50 | 2,048 | 347.14 | 358.68 | 39.27× |
| CLIP | 512 | 86.79 | 98.32 | 6.54× |

The sizes above are the full production files. The gallery indexes existed only in memory. Production filtering evaluates exact similarity over eligible items. Unrestricted production HNSW may fall back to Flat. The app reports the mode actually used. Production includes preprocessing, detection where enabled, object grouping, filtering, ranking and name deduplication. ResNet50 uses its existing cosine cutoff and 80/20 cosine and color blend where color is available. CLIP uses cosine similarity. Neither production ranking nor these filters were used to compute the vector table.

### Metric verification

* Precision@5 is the mean fraction of five neighbors matching the query category. Recall@5 divides the same hit count by the full gallery support of the category before averaging over queries. With many relevant items per class, five results can retrieve only a small fraction. This explains the low recall. Neither metric measures the quality of a particular visual substitution.
* Top-1 is the fraction of queries whose first neighbor shares the category. Full CSV rows are actual labels and columns are predictions. Each matrix sums to 8,638. The PNG shows the ten highest-support actual classes, with other prediction columns summed into Other.
* In ResNet50 Flat, ResNet50 HNSW, CLIP Flat and CLIP HNSW order, diagonal counts were 7,343, 7,337, 7,500 and 7,502. Category hits across 43,190 returned positions were 34,882, 34,872, 35,782 and 35,783. Queries with zero category hits were 379, 381, 312 and 314. Every index returned five distinct neighbors for every query. A zero-hit list is distinct from an empty result.
* ANN recall is the mean intersection of the two Top-5 vector ID sets divided by five. HNSW recovered 43,149 and 43,129 of 43,190 exact positions respectively, ignoring order. Tied candidates with different IDs count as different neighbors.
* Color agreement counts identical metadata color strings among pairs with both labels known. Colors come from product names and can disagree with visible colors. Unknowns are excluded. No visual color ground truth was available.
* Independent recomputation from the returned neighbor arrays checked category metrics, color and ANN overlap. Independent cross-tabulation matched all cells of the four 142 × 142 CSVs. In the Flat matrices, Casual Shoes were called Sports Shoes 83 times with ResNet50 and 50 times with CLIP. The reverse error occurred 74 and 54 times respectively. Machine-readable results and plots are in [ResNet50](resnet50/evaluation/) and [CLIP](clip/evaluation/).

### Preserved historical baseline

These are the previous comparison-page values for the original 8,888 queries. The [ResNet50](../resnet50/evaluation/) and [CLIP](../clip/evaluation/) matrices remain available. The query population and timing environment differ. Changes between these runs cannot be attributed solely to leakage.

| Historical model and index | Top-1 | P@5 | R@5 | ANN R@5 | Mean / P95 ms |
|---|---:|---:|---:|---:|---:|
| ResNet50 Flat | 85.36% | 80.93% | 1.04% | Reference | 20.9239 / 24.0484 |
| ResNet50 HNSW | 85.32% | 80.91% | 1.04% | 99.75% | 0.5920 / 0.7848 |
| CLIP Flat | 87.15% | 83.05% | 1.06% | Reference | 1.8052 / 2.0837 |
| CLIP HNSW | 87.15% | 83.06% | 1.06% | 99.68% | 0.2431 / 0.3233 |

## Review sample for visual relevance

These are actual unrestricted Flat results. For repeatability the sample uses the lexicographically first retained query ID in each of twelve apparel and accessory categories. Inspect local catalogue files by product ID using the metadata image_path. The table is an audit trail. Hide the model columns and ordering from reviewers.

| Category | Query | ResNet50 Top-5 | CLIP Top-5 |
|---|---:|---|---|
| Belts | 10330 | 28590, 15941, 50836, 27828, 34808 | 15936, 10331, 50834, 50831, 34123 |
| Watches | 10107 | 16781, 31846, 10194, 11193, 23271 | 25668, 8211, 29944, 25672, 56343 |
| Sunglasses | 16081 | 16108, 50204, 29094, 16863, 16881 | 21285, 38181, 16848, 38311, 16846 |
| Handbags | 10199 | 21953, 47374, 10243, 42839, 21522 | 33737, 14883, 57231, 25161, 21522 |
| Dresses | 10360 | 10406, 59972, 11130, 48474, 42643 | 10366, 28708, 30811, 27898, 57039 |
| Jeans | 10485 | 11334, 15672, 11281, 15676, 15671 | 10488, 10438, 15560, 11354, 39382 |
| Sports Shoes | 10082 | 8088, 24456, 15518, 26586, 42016 | 17834, 26649, 44739, 15716, 44763 |
| Shirts | 10256 | 14076, 33298, 8737, 13738, 9271 | 10255, 11679, 13934, 11689, 13738 |
| Tshirts | 10006 | 44223, 44226, 28532, 9989, 14006 | 7562, 24214, 14006, 9535, 28508 |
| Shorts | 10004 | 31459, 30610, 30609, 22589, 38566 | 30606, 38566, 14024, 31448, 22589 |
| Formal Shoes | 10128 | 16188, 20684, 16171, 13139, 10274 | 16188, 10146, 21099, 39210, 10147 |
| Casual Shoes | 10144 | 10155, 20716, 13124, 10143, 37251 | 55627, 47194, 17768, 20684, 20716 |

Image inspection across these queries and both lists shows the limits of category metrics. The black handbag 10199 retrieved a red bag 10243 in ResNet50's third position. CLIP retrieved several black bags with different shapes and handles. For dress 10360, CLIP ranked a skirt 10366 first. The watches vary in dial shape and strap style. These are qualitative observations. No human scores were collected.

For independent review, have two reviewers separately inspect the query or object crop with the pooled, deduplicated Top-5 items from each system in randomized order. Remove model names, scores, metadata and ranks. Ask each reviewer to mark each item as unrelated, plausible, or a close visual substitute based on shape, style and material, and record color agreement separately as yes, no or uncertain. Retain original ranks privately. Resolve disagreements with a third reviewer, record agreement before adjudication and report close substitutes per five positions, plausible-or-better per five and empty lists by model. Include failures and a larger random stratified holdout before drawing general conclusions.

## Multi-object and production evaluation

The repository and local catalogue provide product labels and sample images. They contain no independent object boxes, exhaustive instance annotations, pair identities or human relevance judgments. **Detection precision, detection recall, ground-truth box IoU, per-object verifier accuracy, true false-recommendation rate and human visual Precision@5 are unavailable.** The following measurements are regression and proxy checks.

### Original requests

Each row is a fresh multipart request per model with automatic detection. Times include FastAPI processing and response serialization on the local ASGI test client. Both engines returned the same boxes, detection scores and labels as in Phase 4. All 140 ranked IDs matched the accepted Phase 3 order across both engines. HNSW was requested. The detected category filters led to exact Flat retrieval throughout.

| Image | Verified groups | ResNet50 s | CLIP s |
|---|---|---:|---:|
| test_image.jpg | t-shirt, shoes, shorts | 7.328 | 6.213 |
| test_image1.jpg | wristwatch, jeans, shoes, shirt, belt | 11.320 | 9.212 |
| test_image3.jpg | sunglasses, handbag, dress | 8.094 | 7.931 |
| cropped_test.jpg | sunglasses | 8.917 | 9.184 |
| test_image4.jpg | shirt, trousers | 9.223 | 9.589 |

The first four images retained the expected 3, 5, 3 and 1 groups. Both footwear pairs merged two source detections into one recommendation group. The last row remains uncertain and is excluded from the primary proxy. DINO originally labeled the brown belt sunglasses (confidence 0.4061). Verification chose belt (CLIP cosine 0.3276). The two genuine sunglasses cases retained that label. The shirt and shorts corrections were also preserved. Among the 12 accepted groups, the raw DINO label tokens included the expected category for 9 groups and the verifier retained or recovered all 12. This comparison uses accepted output labels and surviving groups only.

Horizontal flips of the three multi-product images retained all 11 labels and group counts. Matching by label and unflipping x coordinates gave mean box IoU 0.993 and minimum 0.963 against the original predictions. This measures repeatability. It gives no evidence about absolute box accuracy.

### Production Top-5 by accepted group

The last column counts matching color tags for ResNet50 and CLIP using the prior phases' descriptive targets. White footwear accepts Sports Shoes or Casual Shoes, brown footwear expects Formal Shoes. Denim accepts blue, navy or black. Other targets use a single category and color. Filters strongly favor category matches. These are regression signals only.

| File and group | ResNet50 product IDs | CLIP product IDs | Target color and hits R / C |
|---|---|---|---|
| test_image.jpg t-shirt | 6590, 10721, 7561, 5437, 31467 | 49961, 2265, 27428, 27448, 5438 | white 5 / 1 |
| test_image.jpg shoes | 3254, 5347, 42273, 3259, 34757 | 6635, 20825, 8990, 39990, 15401 | white 4 / 4 |
| test_image.jpg shorts | 14023, 41234, 30609, 14024, 38562 | 27208, 38568, 13285, 32648, 13300 | black 4 / 3 |
| test_image1.jpg wristwatch | 47995, 40528, 44982, 46460, 44978 | 52681, 36759, 36784, 36771, 36774 | white 3 / 3 |
| test_image1.jpg jeans | 33307, 27204, 13247, 27203, 13262 | 42594, 13261, 38500, 40998, 40997 | blue/black/navy 4 / 5 |
| test_image1.jpg shoes | 57520, 7326, 7866, 7234, 59172 | 7257, 7227, 9696, 7223, 7226 | brown 3 / 3 |
| test_image1.jpg shirt | 14742, 14731, 12380, 26789, 26793 | 14742, 17713, 14758, 14769, 14731 | blue 3 / 4 |
| test_image1.jpg belt | 19891, 14821, 14836, 33478, 14820 | 3721, 3710, 7630, 7626, 7644 | brown 0 / 2 |
| test_image3.jpg sunglasses | 28398, 28400, 21320, 16089, 50207 | 29896, 16096, 17206, 16882, 16842 | black 3 / 4 |
| test_image3.jpg handbag | 5854, 27061, 25013, 57256, 25219 | 27712, 34559, 38453, 34557, 53667 | pink 4 / 5 |
| test_image3.jpg dress | 27196, 42592, 25503, 38998, 34095 | 27196, 50723, 34062, 4992, 34064 | yellow 1 / 1 |
| cropped_test.jpg sunglasses | 28398, 28400, 16089, 16081, 58551 | 29896, 16096, 17206, 29132, 16895 | black 2 / 4 |

Across these 60 positions per engine, category matches were 59/60 for ResNet50 and 60/60 for CLIP. Color hits were 36/60 and 39/60. The separately flagged fifth image added 10 category matches and 7 color hits per model. There were no empty groups in the five originals. Image inspection found several dark striped belts in ResNet50's list and more brown alternatives in CLIP's list. Both engines put yellow dress 27196 first but returned multiple patterned dresses in other colors. Color labels can miss visible shades.

### Additional production cases and failures

The same 12 catalogue queries shown in the review sample also ran through the full automatic pipeline for each model. Production contains these query products, unlike the gallery benchmark. The primary label is the sole catalogue annotation. It may coexist with other clothing.

* The highest-confidence surviving group contained the catalogue category in its original DINO tokens in 8/12 cases, compared with 11/12 after verification. Any-group coverage was 12/12. Footwear subtypes map to shoes. The strongest group in the jeans photo was shoes. These comparisons only measure agreement with the product listing.
* For the first group matching that primary category, exact catalogue subtype matches were 57/60 for ResNet50 and 58/60 for CLIP, with known color matches 30/49 and 32/48. Removing 9 and 7 self matches respectively without replacing them leaves 48/51 and 51/53 category matches and 22/41 and 27/43 color matches. The latter rates have different denominators and are descriptive.
* Out of 23 groups per engine across the 12 queries, ResNet50 returned 91 items with 4 empty groups and one short list. CLIP returned 115 items with zero empty groups. Neither engine returned a wholly empty request. Across all 17 original and additional requests per engine, group emptiness was 4/37 and 0/37. Empty groups can be appropriate for false detections.
* Photo 10107 shows a single watch. The app produced a watch, skirt, second watch and belt. CLIP supplied five skirts and five belts. ResNet50 supplied zero skirts and one belt. In photo 10360 a heel region was labeled wristwatch. CLIP returned five watches for that crop and ResNet50 returned none. This error began with a DINO wristwatch label. The existing guard against converting a DINO shoe into a watch did not apply.
* In jeans photo 10485 the detector separated the worn shoes, both CLIP lists included products 2987 and 35465, and an apparent waistband detection generated belt recommendations. The images for these cases were inspected directly. The watch photo's two unrelated groups and the heel crop alone account for 15 unsupported CLIP recommendations and 1 ResNet50 recommendation. Further errors may remain.
* A separate grouping-only check placed two distinct footwear crops side by side (10082 with 10128, then 10144 with 10128). Both remained separate. This isolates the pairing helper, without testing a new scene through the detector.

## API performance

The client timed multipart submission through receipt of the complete serialized FastAPI response. These are in-process local ASGI timings with cached weights, a local catalogue and test images. They exclude process startup, browser rendering, internet downloads and network transit. A separate live Uvicorn and headless Chrome session tested the UI. All requests were sequential. P95 is interpolated and especially uncertain for small samples.

| Automatic search in seconds | n per engine | ResNet50 mean / median / P95 | CLIP mean / median / P95 |
|---|---:|---:|---:|
| Phase 5 originals | 5 | 8.976 / 8.917 / 10.901 | 8.426 / 9.184 / 9.514 |
| Phase 5 extra catalogue photos | 12 | 9.264 / 9.156 / 10.011 | 9.345 / 9.367 / 10.373 |
| Phase 5 all warm cases | 17 | 9.179 / 9.011 / 10.284 | 9.074 / 9.195 / 10.239 |
| Prior Phase 4 originals, three repeats | 15 | 8.619 / 8.440 / 11.085 | 8.463 / 8.519 / 10.556 |

Mean detection-stage time for the 17 warm requests was 8.628 s for ResNet50 and 8.898 s for CLIP. The first Phase 5 CLIP request for test_image1.jpg took 14.152 s with a cold detector. The prior five cold-detector runs averaged 11.565 s. The cold measurements include lazy detector setup after application startup. CPU variation and small samples preclude a speed comparison based on small differences. Three-second automatic multi-object search remains unsupported on this CPU.

| Direct whole-image API without filters, milliseconds | n | Mean | Median | P95 |
|---|---:|---:|---:|---:|
| ResNet50 Flat | 12 | 234.78 | 237.62 | 278.79 |
| ResNet50 HNSW | 12 | 175.56 | 154.20 | 246.62 |
| CLIP Flat | 12 | 150.23 | 147.00 | 189.18 |
| CLIP HNSW | 12 | 136.92 | 136.56 | 148.63 |

Each configuration had a warmup. The same twelve catalogue uploads ran in rotating configuration order with auto_detect=false. All 48 returned the requested mode without initializing DINO. The frontend sets auto_detect to true for local images in static/script.js and has no single-product switch. No control was added.

## Functional and regression tests

| Area | Evidence |
|---|---|
| Local search | Multipart uploads, both models and both index modes passed. URL search with mocked DNS and image download returned the same IDs as file upload. ResNet50 text uses keywords. CLIP text and combined queries returned scored results in both modes. ResNet50 rejected combined input. |
| Filtering | Separate and combined category, color and gender filters honored case-insensitive selections. Filtered HNSW requests reported Flat. Manual Belts on the five-product image used the corrected belt crop. Selecting Sunglasses on the same image used the whole-image fallback with the selected category. |
| Objects | Automatic results, detection-only endpoint, paired shoes, combined multi-object retrieval, object previews and separate DINO and CLIP fields verified. |
| Validation | Corrupt and empty uploads, missing input, simultaneous URL and file, local URL, invalid model and index, bad Grad-CAM coordinates and unknown product IDs returned the expected errors. Impossible filters and unmatched keywords returned empty lists. Chrome displayed the empty state. |
| Explanations | Verified the ResNet50 80/20 calculation, CLIP cosine and image/text fields, and a decodable Grad-CAM image. Chrome displayed a 224-pixel heatmap, scoring details and actual retrieval mode. |
| Pages | Live headless Chrome loaded all four matrix selections, rendered five text and five upload results, selected CLIP for combined mode and cleared form, file, preview, groups, results and errors on reset. Previously the comparison table was hardcoded and the four static PNG paths had no files. The table now reads the JSON results and each matrix URL serves the matching PNG. |
| HTML fallback | Before the fix both successful and failed POST /search pages matched the blank home page. Chrome now shows the five returned products or the validation error using the existing UI. |
| External search | Mocked shopping, lens image and combined requests, image upload, duplicate-title removal, empty response, provider error and browser card rendering passed. Credential loading was stubbed and external requests blocked. Real provider behavior and availability remain untested. |
| Regression suite | 94 passed in 16.22 seconds in tests/test_project.py including the duplicate-aware split regression. Node syntax and Git whitespace checks passed. The two root-level interactive scripts have no pytest tests and execute model and GUI code on import. |

## Configuration and repository review

Prefer CLIP with HNSW for unrestricted image, text and combined retrieval based on the measured category, color and latency results. Keep exact Flat retrieval for filtered candidates, ResNet50 for Grad-CAM and its existing ranking, and the accepted DINO settings for automatic discovery. Use the existing API bypass for known single products. Keep the local catalogue as the default source. No ranking, model, resolution, threshold, thread or frontend layout changes were made in Phase 5.

### Structure and execution

* app.py and config.py provide the API, model lifecycle and settings. templates/ and static/ provide Jinja, JavaScript and CSS.
* data/ contains raw metadata. preprocessing/ validates images, cleans metadata, detects and groups objects. feature_extraction/ supplies the two encoders. indexing/ handles FAISS. retrieval/ provides image, CLIP, keyword, explanation and optional external paths.
* outputs/ contains the production metadata, split IDs, mappings, embeddings and indexes. evaluation/ builds the gallery-only benchmark. benchmark/ includes the historical and duplicate-aware results. tests/ contains the automated suite. Docs/ contains project references.

Run from the repository root in PowerShell with the existing environment and cached model weights. Use the actual local image directory for evaluation. The application looks for data/images or data/data before its Kaggle resolver. Tests here explicitly pointed the resolver at the existing cached data. The commands below leave production vectors and indexes untouched. The evaluation commands refresh only duplicate-aware results.

```powershell
$images = Join-Path $env:USERPROFILE '.cache\kagglehub\datasets\nirmalsankalana\fashion-product-text-images-dataset\versions\1\data'
.\.venv\Scripts\python.exe -m pytest -q tests
.\.venv\Scripts\python.exe -m evaluation.evaluation --model resnet50 --image-dir $images
.\.venv\Scripts\python.exe -m evaluation.evaluation --model clip --image-dir $images
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```

### Phase 5 changes

| Path | Net lines | Reason |
|---|---:|---|
| evaluation/split_dataset.py | +43 | In-memory exact-photo split with deterministic representatives and conflict exclusions |
| evaluation/evaluation.py | +38 | Apply the split, collect known color agreement and save isolated metrics and matrices |
| tests/test_project.py | +15 | Regression for cross-split, within-split, same-size distinct and conflicting examples |
| app.py | +21 | Serve validated matrix paths, supply comparison data and forward HTML search results |
| templates/index.html | −12 | Render measured benchmark values and HTML search success or error |
| static/script.js | +7 | Reuse the existing result renderer for both HTML and API search |
| requirements.txt | +1 | Declare python-dotenv, already installed and imported unconditionally by external_search.py |

Net source line counts are relative to the accepted working tree, ignoring final newline differences. The new benchmark/duplicate_aware/ directory contains this report, two metrics JSON files, four complete matrix CSVs and four PNGs. SHA-256 comparisons confirmed all 11 original outputs and 14 historical benchmark files were unchanged. Previous uncommitted work remains in place.

### Deferred cleanup and readiness

* The README is a short ResNet50 summary and omits CLIP, detection, setup, asset prerequisites and current evaluation. Docs/Onkar_Dataset_Management.md reports the 44,441 to 44,434 cleaning step, an older 46-test result and a filename-based duplicate count. Clarify that distinction before publication.
* Candidates for review include the unused PIL.Image import in retrieval/external_search.py, the unused DETECTION_MAX_AREA_RATIO constant, interactive test_detection.py and test_dino.py, old YOLO weights, weights/ViT-B-32.pt and clip_training.zip. The application uses the Transformers CLIP model. Check provenance before removing any local artifacts. Ultralytics belongs to the old demo only. pytest and httpx are test tooling. No additional runtime dependency was installed.
* The local .env file is ignored and absent from the Git index. Tracked filenames showed no credential files. Secret values were not read. The check covered filenames and ignore rules only. A full history and content review remains outstanding. Review .env variants and the unignored training archive before staging. Weights, caches, environments and raw photo directories are ignored. Existing outputs include tracked LFS embedding and index files despite ignore rules. GPU logs and plots are also tracked. Decide their distribution and retention explicitly. No files were removed.
* retrieval/explainability.py is currently untracked and required by app.py. Include it in any future submission after approval. The five sample images and Phase 5 results also remain untracked. Confirm redistribution rights and artifact availability before publishing.
* A controlled demo is reasonable. General deployment requires an annotated test set, independent visual review, attention to false and duplicate groups, CPU latency and concurrency tests, reproducible clean-environment setup and a separate release review. No cleanup, documentation finalization, staging, commit or push was performed.
