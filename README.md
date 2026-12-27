# cropgain-lab

Mô hình exact (phân số `Fraction`, không Monte Carlo, thư viện chuẩn
thuần) về câu hỏi: **gain đo được của một visual crop trong đánh giá
hướng không gian phụ thuộc bao nhiêu vào lựa chọn baseline (giữ đáp
án đầu vs retry ảnh đầy đủ) và luật chấm (đúng hướng exact vs trắc
nghiệm có/không distractor kề) — và dấu của gain đảo ở đâu?**

Lấy cảm hứng từ abstract của *Baseline Selection and Scoring Rules
Affect Measured Gains in Spatial Crop Evaluation* (Xizhe Zhang, Fan
Shi, Mianzhao Wang, Jiangpeng Zheng, Xu Cheng, Shengyong Chen,
arXiv:2612.40812, nộp 24/12/2026). Lab này chỉ đọc abstract, **không
tái lập** thí nghiệm của tác giả (khẳng định của tác giả: trên 996
item ViewSpatial-Bench, crop cho Qwen2.5-VL-7B thêm 49 đáp án trắc
nghiệm đúng so retry nhưng chỉ 11 đáp án đúng hướng exact; trên
1.838 item gain ròng 61 so retry, không rõ lợi thế so giữ đáp án
đầu; panel chung 208 item hai model hoà 26 đáp án exact khi retry
nhưng loại distractor kề đổi mạnh gain đo được). Mọi số dưới đây là
của mô hình tự hình thức hoá trong repo này.

## Mô hình

- Hướng nằm trên chu trình 8 vị trí (0..7); theo đối xứng, hướng
  đúng là 0. Mỗi nhánh đánh giá (initial / retry / crop) là một phân
  phối xác suất trên vị trí dự đoán.
- Luật chấm là một *hit set*: tập vị trí dự đoán được tính đúng.
  Trắc nghiệm: model chọn option gần nhất (khoảng cách vòng) với
  hướng dự đoán, hoà theo luật tie-break khai báo (`truth` / `away`
  / `first` / `last`); đúng khi option được chọn là hướng đúng.
- Census: lưới phân phối trọng số nguyên trên các offset
  {−2..+2} (242 phân phối, 58.564 cặp) và {−1,0,+1} (63 phân phối);
  census bộ ba baseline 250.047; census loại item 10.077.696.

## Phát hiện chính (exact, `benchmarks/run.py`, 10 bảng, ~24 giây)

- **Trắc nghiệm có distractor kề {±1, đối diện} ≡ chấm exact** ở mọi
  luật tie-break: hit set đều là {0}. Loại distractor kề thành
  {±2, đối diện} thì hit set là {−1,0,+1} hay {0} **tuỳ hoàn toàn
  tie-break** (tie về hướng đúng / option đầu → tolerant; tie tránh
  hướng đúng / option cuối → exact). Toàn bộ "hiệu ứng loại
  distractor kề" trong mô hình này là hiệu ứng tie-break cộng dung
  sai một bước hướng.
- **Contrast dạng đóng**: gain(MC không-kề, tie=truth) −
  gain(exact) = khối lượng offset ±1 của crop trừ của baseline,
  khớp 58.564/58.564 cặp census. Gain trắc nghiệm phình ra đúng
  bằng lượng khối lượng crop dồn vào hai hướng kề.
- **Đổi luật chấm đảo dấu gain 25,82% cặp** (15.124/58.564 đảo
  nghiêm ngặt exact ↔ MC không-kề, thêm 11.512 cặp chạm 0); layout
  một phía {+1,+2,đối diện} tie=away đảo 18,70% (10.952/58.564).
  Tie=away ở layout đối xứng thì không đảo cặp nào — vì nó *là*
  exact.
- **Đổi baseline đảo dấu gain 23,20% bộ ba** (58.000/250.047 đảo
  nghiêm ngặt gain-vs-initial ↔ gain-vs-retry, 47.508 chạm 0), chưa
  cần đổi luật chấm.
- **Retry là lần rút lại ăn mất gain**: initial exact 0,3000, crop
  0,3333 (gain +0,0333 so initial), nhưng retry rút lại một nửa về
  phân phối redraw tốt hơn (0,4545) đã đưa gain-vs-retry xuống
  −0,0439, trong khi gain MC không-kề vẫn +0,0742. Crop thắng
  initial, thua retry, và thắng theo luật trắc nghiệm — cùng một
  bộ dự đoán, ba kết luận.
- **Chọn panel theo kết quả lịch sử chế tạo gain**: panel đầy đủ gain
  0,0000; panel chỉ gồm item initial sai gain **+0,1714**; chỉ gồm
  item initial đúng gain **−0,0923**. Census 10.077.696 bộ ba loại
  item: chọn panel theo initial-sai đảo dấu gain so panel đầy đủ ở
  10,21% trường hợp.
- **Lỗi góc và exact-hit ngược dấu nhau**: crop đưa khối lượng từ
  đối diện về ±1 cải thiện lỗi góc trung bình 2,0000 → 0,6667 bước
  45° nhưng exact-hit tụt 0,4444 → 0,3333 (gain MC không-kề
  +0,5556). Census: dấu gain exact và dấu cải thiện lỗi góc bất
  đồng 10,75% cặp (6.294/58.564).
- **Layout distractor là một núm vặn**: 35 cách chọn 3 distractor chỉ
  cho 8 hit set phân biệt (exact ×5, tolerant ×8, một phía ×7+×7,
  …). Với hai nhánh cố định (lỗi crop lệch +1, baseline lệch −1,
  exact gain −0,1250), gain trắc nghiệm trải **−0,5000 đến +0,2500**
  tuỳ layout: 10/35 layout dương, 25/35 âm.
- **Parser invalidity**: crop exact 0,5500 so baseline 0,5000; nếu
  20% output crop không parse được (baseline 5%) và invalid tính là
  sai, gain thành **−0,0350**; loại invalid khỏi mẫu số thì gain giữ
  +0,0500 ở mọi tỉ lệ invalid. Cách xử lý invalid một mình đảo dấu.
- **Panel hữu hạn**: gain ghép cặp thật +0,0200/item vẫn cho
  P(gain đo được < 0) = 0,2473 ở n=50, **0,1517 ở n=208**, 0,0568 ở
  n=567, 0,0198 ở n=996 (DP exact). Gain thật +0,0100 ở n=208:
  P(âm) = 0,2483 — panel cỡ vài trăm item không phân biệt nổi dấu
  của gain một điểm phần trăm.

## Chạy

```bash
python3 -m unittest discover -s tests   # 18 test
python3 benchmarks/run.py               # 10 bảng exact, ~24 giây
```

## English summary

Exact rational model of how baseline choice (keep initial answer vs
full-image retry) and scoring rules (exact direction vs multiple
choice with/without adjacent distractors) move measured crop gains
on an 8-direction cycle. MC with adjacent distractors is identical
to exact scoring under every tie rule; excluding adjacent
distractors makes the hit set depend entirely on tie-breaking, and
the gain contrast equals the difference in adjacent-offset mass
(verified on all 58,564 census pairs). Changing only the scoring
rule flips the gain sign in 25.82% of pairs; changing only the
baseline flips it in 23.20% of triples; selecting a panel on
historical outcomes flips it in 10.21% of item-type censuses.
Distractor layout alone moves one fixed pair's MC gain from −0.50
to +0.25 across 35 layouts, parser-invalid handling flips the sign
by itself, and a true +0.02/item paired gain still measures negative
with probability 0.1517 on a 208-item panel. Inspired by the abstract
of arXiv:2612.40812; the authors' experiments are not reproduced.
