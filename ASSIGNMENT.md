# Project 19: Data Freshness Simulator in a Multi-Node IoT Network
*(پروژه ۱۹: شبیه‌ساز تازگی داده در شبکۀ چندگره‌ای IoT)*

- **Teaching Assistant (دستیار آموزشی):** Mahdi Borhaninejad (مهدی برهانی‌نژاد)
- **Project Type (نوع پروژه):** Practical (عملی)

---

## 1. Project Idea (ایدۀ پروژه)

Several IoT devices send periodic measurements to a local gateway, and the gateway forwards them over a constrained link to a central server. When the link capacity drops or the connection is interrupted, the gateway queue grows and the server may observe data that is stale yet "newly received". The student will build a discrete-event simulator to study the effect of sampling rate, packet loss, retransmissions, and message selection policies on information freshness (Age of Information / AoI).

> چند دستگاه IoT اندازه‌گیری‌های دوره‌ای را به درگاه محلی می‌دهند و درگاه آن‌ها را از یک لینک محدود به سرور مرکزی می‌فرستد. وقتی ظرفیت این لینک کم می‌شود یا ارتباط قطع می‌شود، صف درگاه رشد می‌کند و سرور ممکن است داده‌ای قدیمی اما «تازه‌دریافت‌شده» ببیند. دانشجو شبیه‌ساز رویدادگسسته‌ای می‌سازد که اثر نرخ نمونه‌برداری، ازدست‌رفتن بسته، بازارسال و سیاست انتخاب پیام را بر تازگی اطلاعات بررسی کند.

---

## 2. Tools & Inputs (ابزار و ورودی‌ها)

| Item (مورد) | Purpose (کاربرد) |
| --- | --- |
| `Python 3` & `heapq` | Execute events in chronological order (اجرای رویدادها به ترتیب زمان) |
| `JSON` files | Number of nodes, link capacity, error rate, queue size, and message transmission energy (تعداد گره‌ها، ظرفیت لینک، نرخ خطا، اندازۀ صف و انرژی ارسال پیام) |
| `pandas` & `matplotlib` | Trace analysis and plotting (تحلیل ردگیری و نمودار) |

### Configuration & Reproducibility Notes
- A sample configuration includes multiple nodes with different sampling periods, one gateway, one server, and a constrained link between the gateway and server.
- Values for capacity, transmission time, loss probability, and energy cost are **scenario parameters only** and must **not** be presented as specifications of any real-world radio.
- All policies must be evaluated using the **same data sequence** and the **same network error seed**.

> پیکربندی نمونه شامل چند گره با دوره‌های متفاوت، یک درگاه، یک سرور و لینک محدود میان آن دو است. مقدارهای ظرفیت، زمان انتقال، احتمال ازدست‌رفتن و هزینۀ انرژی فقط پارامتر سناریو هستند و نباید به عنوان مشخصات یک رادیوی واقعی معرفی شوند. همۀ سیاست‌ها باید از همان دنبالۀ داده و همان بذر خطای شبکه استفاده کنند.

---

## 3. Core Tasks (کارهای اصلی)

1. **Event Engine (موتور رویداد):**
   - Run the following events on the simulation clock: sampling, message arrival at queue, transmission start and end, ACK reception, retransmission timeout expiration, and link disconnection/reconnection.
   - Each message must carry a `node_id` (شناسۀ گره), `sequence_number` (شمارۀ ترتیبی), and `sampling_time` (زمان نمونه‌برداری).

2. **Server & Freshness (سرور و تازگی):**
   - The server must only accept a message as the current state if its sequence number is newer than the last accepted message from that same node.
   - Duplicate message receptions must be logged, but must **not** roll back or alter the data age.
   - Compute the **mean** and **95th percentile** of data age at the server for each node from the time-series trace.

3. **Transmission / Selection Policies (سیاست‌های ارسال):**
   Compare three policies under the **same link capacity** and **same retransmission budget**:
   1. **Send all samples (FIFO / Drop-tail or normal queue):** Send every generated sample.
   2. **Replace-older-in-queue (Drop/Replace per node):** Discard an older sample in the queue when a newer sample from the same node arrives.
   3. **Max-predicted-age-reduction (AoI-optimal / Greedy selection):** Select the message from the gateway queue that yields the largest predicted reduction in data age at the server.

4. **Communication Cost (هزینۀ ارتباط):**
   - Read the hypothetical energy per transmission attempt from the scenario JSON file.
   - Record: number of transmissions, retransmissions, expired/dropped messages, and total calculated energy.
   - Interpret results strictly within the scope of this energy model.

5. **Correctness & Sensitivity Testing (آزمون درستی و حساسیت):**
   - Verify a **single-node, error-free** case against manual (hand) calculation.
   - Test **saturated link**, **temporary link outage**, and **packet loss** scenarios.
   - Evaluate sensitivity of the results to **data generation rate**, **link capacity**, and **error rate** across several pre-registered scenarios.

---

## 4. Outputs & Evaluation Criteria (خروجی و معیار ارزیابی)

### Deliverables
- Simulator source code
- Scenario files & random seeds
- Event traces (logs)
- Final report

### Required Report Metrics & Plots
- For each policy:
  - Mean data age
  - 95th percentile data age
  - Share of timely (on-time) messages
  - Number of retransmissions
  - Traffic consumption
  - Calculated energy
- Required plots:
  - **Time-series plot** of data age during link disconnection and reconnection
  - **Trade-off plot** showing the relationship between data freshness and communication cost

### Evaluation Notes
- Results must come directly from running the simulator.
- If a selective policy performs worse than the simple policy in any scenario, the student must explain the cause using queue and link logs.
- No policy is required to outperform the others as a prerequisite for acceptance.
