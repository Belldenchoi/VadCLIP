import fs from 'node:fs/promises';
import path from 'node:path';
import crypto from 'node:crypto';
import zlib from 'node:zlib';

const ROOT = 'D:/VAD-CLIP/VadCLIP';
const OUT = path.join(ROOT, 'reports/topk_variants');
const STEM = 'BAO_CAO_TONG_HOP_PHUONG_PHAP_VA_KET_QUA_2026-10-09';
const recent = JSON.parse(await fs.readFile(path.join(OUT, 'PHAN_TICH_LOG_MOI_2026-10-09.json'), 'utf8'));
const previous = JSON.parse(await fs.readFile(path.join(ROOT, 'tools/topk_report_20260924/analysis.json'), 'utf8'));
const byNewName = new Map(recent.runs.map(r => [r.file, r]));
const oldRuns = previous.runs.map((r, i) => ({...r, reportId: 'H' + String(i + 1).padStart(2, '0')}));
const newRuns = recent.new_files.map((name, i) => ({...byNewName.get(name), reportId: 'N' + (i + 1)}));
const allRuns = [...oldRuns, ...newRuns];
const byFile = new Map(allRuns.map(r => [r.file, r]));
const pct = value => (value * 100).toFixed(4).replace('.', ',');
const pp = value => (value >= 0 ? '+' : '') + value.toFixed(4).replace('.', ',');
const dec = (value, n=6) => value.toFixed(n).replace('.', ',');
const digest = bytes => crypto.createHash('sha256').update(bytes).digest('hex');

for (const run of allRuns) {
  const bytes = await fs.readFile(path.join(ROOT, run.path));
  if (digest(bytes) !== run.sha256) throw new Error('Log hash changed: ' + run.file);
  const text = bytes.toString('utf8').replace(/^\uFEFF/, '');
  const values = [...text.matchAll(/AUC1\s*[:=]\s*([\d.eE+-]+)/g)].map(m => Number(m[1]));
  if (values.length !== 120 || values.some((value, i) => value !== run.rows[i].auc1)) {
    throw new Error('AUC1 extraction mismatch: ' + run.file);
  }
  const best = run.rows.reduce((a, b) => a.auc1 >= b.auc1 ? a : b);
  if (best.auc1 !== run.peak.auc1 || best.line !== run.peak.line) throw new Error('Peak mismatch: ' + run.file);
  const lines = text.split(/\r\n|\r|\n/);
  const end = run.rows.find(r => r.index === best.index + 1)?.line ?? lines.length + 1;
  const block = lines.slice(best.line - 1, end - 1).join('\n');
  for (const [key, pattern] of [['auc2', /AUC2\s*[:=]\s*([\d.eE+-]+)/], ['ap1', /(?<!m)AP1\s*[:=]\s*([\d.eE+-]+)/], ['ap2', /AP2\s*[:=]\s*([\d.eE+-]+)/]]) {
    const match = block.match(pattern);
    if (!match || Number(match[1]) !== best[key]) throw new Error('Aligned metric mismatch: ' + run.file + ' ' + key);
  }
}

const blocks = [];
const add = (type, text, extra={}) => blocks.push({type, text, ...extra});
const table = (caption, headers, rows, widths, extra={}) => blocks.push({type:'table', caption, headers, rows, widths, ...extra});
const heading = (text, level=1) => add('heading', text, {level});
const p = text => add('paragraph', text);
const bullet = text => add('bullet', text);
const eq = text => add('equation', text);
const caption = text => add('caption', text);
const s = newRuns.find(r => r.method === 'S');
const sp = newRuns.find(r => r.method === 'SP');
const historicalR = byFile.get('segment_a_conv3_smooth_a.txt');
const historicalBaseline = byFile.get('ucf_baseline_original_seed234_rerun.txt');

add('title', 'BÁO CÁO TỔNG HỢP THÍ NGHIỆM VADCLIP');
add('subtitle', 'Phương pháp và kết quả UCF-Crime · cập nhật log ngày 09/10/2026');
p('Phạm vi: 31 log lịch sử và 5 log mới, tổng cộng 36 run và 4.320 lần đánh giá. Báo cáo giải thích các phương pháp đã làm, ghi điểm số có nguồn và bổ sung kết quả Temporal-A, snippet ranking, PCA.');
add('lead', 'Kết quả chính: SP đạt AUC1 87,5661%, tăng 0,1389 điểm phần trăm so với S cùng seed 234, nhưng vẫn thấp hơn mốc Temporal-A lịch sử 88,1147%. Ba seed Temporal-A mới đạt 86,5998% ± 0,3097 điểm phần trăm.');

heading('1. Dữ liệu, cách chấm điểm và quy tắc đọc kết quả');
p('VadCLIP huấn luyện từ feature CLIP .npy đã trích xuất, không đọc video thô trong mỗi epoch. Sau tiền xử lý, mỗi video có tối đa 256 vị trí, feature 512 chiều. T là số vị trí hợp lệ; padding được loại khỏi các phép chọn và loss.');
p('C là nhánh phân loại bất thường (logits1 / CLAS2), A là nhánh căn chỉnh ngôn ngữ–hình ảnh (logits2 / CLASM). Khi test, score C = sigmoid(logits1); score A = 1 − softmax(logits2)[Normal]. AUC1/AP1 thuộc C; AUC2/AP2 thuộc A.');
p('Trong tất cả bảng kết quả, AUC1 là giá trị cao nhất của run. AUC2, AP1, AP2 và mean mAP đi cùng lần đánh giá đó; không ghép đỉnh riêng của các metric thành kết quả của một checkpoint. Đơn vị metric là %, chênh lệch là điểm phần trăm.');
p('Trainer hiện tại chọn checkpoint theo test AUC1 rồi nạp lại model best ở cuối epoch. Điểm “best” phản ánh protocol lịch sử có dùng test để chọn model và ảnh hưởng quỹ đạo train; đây chưa phải kết quả trên validation độc lập.');

heading('2. Các phương pháp đã triển khai');
heading('2.1. Baseline và các biến thể pooling', 2);
p('Baseline gốc — Hard Top-K mean: chọn K vị trí có logit lớn nhất và lấy trung bình; A làm riêng cho từng lớp. K = min(T, floor(T/16) + 1). Ví dụ T = 256 cho K = 17. Baseline tác giả chạy bằng src/ucf_train.py; --topk-pooling mean trong trainer variants không được tự coi là bản tái lập baseline gốc.');
eq('z = mean{x_t : t ∈ TopK(x, K)}');
p('Soft Top-K: vẫn chọn tập K cứng, sau đó dùng softmax trong tập đó để tổng hợp có trọng số. Nhiệt độ τ nhỏ làm tập trung vào logit cao, τ lớn tiến gần trung bình đều. Đây là thay đổi cách pooling, không phải chọn mềm trên toàn video.');
eq('w_t = exp(x_t / τ) / Σ_(j∈TopK) exp(x_j / τ);   z = Σ_(t∈TopK) w_t x_t');
p('Multi-K: tính Hard Top-K mean ở các tỷ lệ 1%, 5%, 10%, 20% rồi trung bình các kết quả; các K trùng nhau được gộp. Với T = 256, các K là 3, 13, 26, 52.');
p('AIS: dùng score C detach của cặp Normal–Anomaly để chọn một K thích nghi chung, với ngưỡng score 0,9 và K tối thiểu 1. K phụ thuộc độ tin cậy và biến thiên temporal của cặp; vị trí được chọn vẫn có thể rời rạc.');
p('Lịch nhiệt độ A: trong Soft Top-K, giữ τ_C = 1, giảm τ_A từ 2 xuống 1 trong epoch 1–4 rồi giữ 1. Đối chứng phù hợp là Soft Top-K nhiệt độ cố định.');

heading('2.2. Các cơ chế temporal và cấu hình R', 2);
p('Conv1D trung bình cố định: smooth_temporal_scores dùng kernel đều, depthwise theo lớp, padding replicate. Kernel 3 lấy trung bình lân cận; kernel 1 là phép đồng nhất. Đây là phép làm trơn logit trước loss, không phải convolution head có trọng số học được.');
p('Segment liên tiếp: xét mọi cửa sổ dài K và chọn cửa sổ có trung bình cao nhất cho từng lớp. Khác Hard Top-K, các vị trí trong một cửa sổ phải liền kề trên chuỗi đã tiền xử lý.');
eq('z_c = max_s [(1/K) Σ_(t=s..s+K−1) v_t,c]');
p('TV loss: phạt chênh lệch xác suất bất thường giữa hai vị trí hợp lệ liền kề. TV A dùng pA = 1 − P(Normal); TV C dùng sigmoid(logits1). Conv1D, segment pooling và TV là ba cơ chế khác nhau.');
eq('L_TV,A = mean_(video,T>1) [(1/(T−1)) Σ_t |pA_(t+1) − pA_t|]');
p('R — Temporal-A: C giữ Hard Top-K gốc, kernel C = 1, không C segment hoặc TV C. A dùng Conv1D k3 + segment liên tiếp; TV A có trọng số 0,05. Segment và TV bật từ epoch 1. Đánh giá vẫn dùng score gốc, không làm trơn inference.');
eq('L_R = L_base (C Hard Top-K, A Conv1D + segment) + 0,05 L_TV,A');

heading('2.3. S — thêm ranking ở mức snippet của C', 2);
p('S giữ R và thêm loss xếp hạng trên score C. Chọn Top-K snippet của video Anomaly, so với score snippet lớn nhất của từng video Normal. Các cặp video và các snippet được lấy trung bình với masking valid length. Loss dùng hinge, margin 0,1; trọng số 0,1; bắt đầu epoch 3.');
eq('L_snippet = mean_(a,b,i∈TopK(a)) max(0; 0,1 + max_j pC_b,j − pC_a,i)');
p('Ví dụ positive score [0,75; 0,45] và max score Normal = 0,50: hai hinge loss là 0 và 0,15, nên loss trung bình = 0,075; nhân trọng số 0,1 được 0,0075. Ví dụ chỉ minh họa phép tính, không phải metric đo từ dataset.');
eq('L_S = L_R + 0,1 L_snippet');
p('Đây là snippet ranking mới, khác c_pairwise_ranking cũ ở mức điểm video. Các run S/SP tắt C-ranking cũ, Dual-K và AIS để giữ ranh giới ablation.');

heading('2.4. SP — thêm Normal-subspace PCA', 2);
p('SP giữ S và thêm PCA trên representation encode_video đã học, sau L2 normalization. Fit chỉ trên các video Normal thuộc train; mean μ và basis U được cố định sau calibration, không whitening và không dùng test để fit.');
eq('e(h) = ‖(h − μ) − U Uᵀ(h − μ)‖²');
p('L_normal giảm residual trung bình của Normal. L_residual đòi residual của snippet Anomaly được chọn theo score C cao hơn max residual Normal với margin 0,1. L_PCA = L_normal + L_residual; gradient đi về encoder, basis PCA không nhận gradient.');
eq('L_SP = L_R + 0,1 L_snippet + 0,01 (L_normal + L_residual)');
p('Run mới dùng rank 64; fit epoch 3 trên 128 video Normal, tối đa 32 snippet/video, fit seed 0. PCA không thay score tại test.');

heading('2.5. Các nhánh nghiên cứu khác', 2);
p('Direct class prototypes: thay Learnable Prompt và Visual Prompt của A bằng prototype cố định từ CLIP text encoder. Đã thử Top-5 mean, lọc diversity, weighted Top-K và kết hợp diversity + weighted; temporal encoder và C giữ đường gốc. Điểm từng run nằm ở phụ lục.');
p('Dual-K: bộ chọn bằng chứng/rủi ro riêng cho C và A, với diagnostic về K và dual variables. Đây là một hướng riêng; không được gán cho log S/SP hoặc các log Temporal-A mới.');
p('C-ranking ở mức video đã có code nhưng bộ log đang tổng hợp không có run riêng để gán điểm cho cơ chế đó. Weighted TV theo feature và Magnitude Contrastive Loss là hướng thiết kế đã thảo luận; chưa có log triển khai tương ứng trong bộ dữ liệu này.');

heading('3. Kết quả lịch sử để đối chiếu');
p('Bảng giữ toàn bộ các cặp P100–T4 đã báo cáo trước. Nhãn GPU kế thừa xác nhận của người chạy trong báo cáo cũ; header log không đo model GPU. Chênh lệch giữa hai run không chứng minh GPU là nguyên nhân, vì môi trường và dữ liệu chưa được khóa bằng fingerprint.');
const pairs = previous.pairs.map(pair => {
  const a=byFile.get(pair.old_file), b=byFile.get(pair.new_file);
  return [pair.method, a.reportId, pct(a.peak.auc1), b.reportId, pct(b.peak.auc1), pp((b.peak.auc1-a.peak.auc1)*100)];
});
table('Bảng 1. AUC1 tốt nhất của các cặp lịch sử (%)', ['Phương pháp','ID cũ','P100','ID rerun','T4','Δ T4−P100'], pairs, [3340,720,1250,850,1250,1950]);
caption('Nguồn: các ID H trong phụ lục, kiểm tra lại SHA256 và AUC1 trực tiếp từ log. Bảng không chọn thêm seed tốt nhất ngoài cặp đã có.');
p('Mốc R lịch sử đạt AUC1 88,1147%, cao hơn baseline gốc rerun T4 87,9225% khoảng 0,1922 điểm phần trăm. Đây là kết quả từng run; bộ log mới bên dưới giúp kiểm tra độ nhạy theo seed và tác động của các loss phụ.');

heading('4. Năm log mới và kết quả từng seed');
p('Ba log R chạy ngày 05–06/10; S chạy 07/10; SP chạy 08/10. Các file được tải về ngày 09/10/2026. Timestamp bên trong log không ghi múi giờ. Bạn xác nhận R dùng seed 3407, 345, 789 và cùng GPU T4; seed 234 của S/SP được ghi trực tiếp trong header.');
table('Bảng 2. Log mới và ánh xạ thí nghiệm', ['ID','File log','Phương pháp / seed'], newRuns.map(r => [r.reportId,r.file,r.method+' / '+r.seed_effective]), [600,5960,2800]);
p('Cả 5 run: 10 epoch, 125 batch/epoch, 120 lần đánh giá/run; batch flag 64 cho mỗi loader Normal và Anomaly, tổng 128 video/batch; AMP tắt, accumulation = 1. LR ghi trong log: 2e-5 → 2e-6 → 2e-7. Không thấy startup resume hoặc lỗi NaN/Inf, OOM, Traceback.');
table('Bảng 3. Metric tại checkpoint đạt AUC1 cao nhất (%)', ['Run / seed','AUC1','AUC2','AP1','AP2','mAP','Epoch / mốc batch'], newRuns.map(r => [r.method+' / '+r.seed_effective,pct(r.peak.auc1),pct(r.peak.auc2),pct(r.peak.ap1),pct(r.peak.ap2),dec(r.peak.map*100,2),r.peak.epoch+' / '+r.peak.batch]), [1900,1200,1200,1100,1100,900,1960]);
caption('mAP là trung bình các ngưỡng IoU 0,1–0,5. Mốc batch là dòng training được ghi gần nhất trước evaluation. Theo code hiện tại, mốc 10 tương ứng đánh giá sau batch 11; mốc 120 tương ứng sau batch 121.');
table('Bảng 4. AUC1 cuối log và trung bình giai đoạn cuối (%)', ['Run / seed','AUC1 cuối','Mean epoch 8–10','VRAM đỉnh'], newRuns.map(r => [r.method+' / '+r.seed_effective,pct(r.last.auc1),pct(r.late_mean),r.summary.at(-1).peak_vram]), [2600,2060,2700,2000]);
p('Ba seed R mới: mean AUC1 tốt nhất = 86,5998%; sample standard deviation = 0,3097 điểm phần trăm (ddof = 1). Range = 0,5967 điểm phần trăm. S/SP chỉ có một seed 234, nên chưa tính mean/std cho hai hướng này và chưa so theo cặp với ba R mới.');

heading('5. Diễn biến từng epoch và trạng thái loss');
p('Bảng ghi AUC1 cao nhất trong 12 lần đánh giá của từng epoch. R lịch sử được giữ để thấy thời điểm các run cùng khởi đầu rồi tách quỹ đạo.');
table('Bảng 5. AUC1 tốt nhất từng epoch (%)', ['Epoch','R 3407','R 345','R 789','S 234','SP 234','R cũ'], Array.from({length:10},(_,i)=>[String(i+1),...newRuns.map(r=>pct(r.epochs[i].best)),pct(historicalR.epochs[i].best)]), [720,1440,1440,1440,1440,1440,1440]);
p('R lịch sử, S và SP khớp toàn bộ AUC1/AUC2/AP1/AP2/mean mAP ở 24 lần đánh giá của epoch 1–2. Lần khác đầu tiên xuất hiện ở epoch 3, đúng lúc snippet/PCA loss bật. Đây là bằng chứng khởi đầu rất tương đồng, nhưng không thay thế kiểm tra commit, dependencies và checksum feature/CSV.');
const fit=recent.derived.pca_fit;
p('PCA fit một lần tại epoch 3: '+fit.videos+' video Normal, '+fit.samples.toLocaleString('vi-VN')+' mẫu, rank '+fit.rank+', effective rank '+fit.effective_rank+', explained variance '+dec(fit.explained_variance*100,4)+'%. Không có marker fit lại trong log.');
const diagnosticFields=[['avg_snippet_violation','Vi phạm snippet (%)',100],['avg_snippet_negative_max_mean','Max score Normal',1],['avg_weighted_snippet','Snippet loss có trọng số',1],['avg_pca_violation','Vi phạm residual (%)',100],['avg_pca_normal','PCA normal loss',1],['avg_pca_residual','PCA residual loss',1],['avg_weighted_pca','PCA loss có trọng số',1]];
table('Bảng 6. Trung bình chẩn đoán loss theo epoch', ['Chẩn đoán','S e3','S e10','SP e3','SP e10'], diagnosticFields.map(([field,label,scale])=>[label,...[[s,2],[s,9],[sp,2],[sp,9]].map(([r,i])=>r.summary[i][field]===undefined?'—':dec(r.summary[i][field]*scale))]), [3360,1500,1500,1500,1500]);
p('Snippet hinge đã có ít cặp vi phạm ngay khi bật, khoảng 1,45–1,52%. Ở S, weighted snippet loss khoảng 0,0001–0,0002. Ở SP, vi phạm residual giảm từ 60,6992% xuống 37,5072%, nhưng normal reconstruction loss tăng từ 0,080786 lên 0,114639. Basis cố định có thể kém phù hợp hơn khi encoder thay đổi; không mô tả toàn bộ PCA loss là giảm đều.');

heading('6. Nhận xét từ kết quả mới');
bullet('PCA có lợi ích nhỏ so với S cùng seed 234: AUC1 đỉnh +0,1389 điểm phần trăm; lần đánh giá cuối +0,1922; mean AUC1 epoch 8–10 +0,2346. Đây là tín hiệu của một cặp run, chưa phải cải thiện ổn định qua nhiều seed.');
bullet('Tại checkpoint AUC1 tốt nhất, SP so với S tăng AUC2 +0,5063, AP2 +0,8978 và mean mAP +0,50 điểm phần trăm; AP1 giảm 1,0527 điểm phần trăm. Cần báo đầy đủ metric thay vì chỉ chọn chiều tăng.');
bullet('So với R lịch sử 88,1147%, S giảm 0,6875 và SP giảm 0,5486 điểm phần trăm. So với baseline gốc T4 87,9225%, mức giảm lần lượt là 0,4953 và 0,3564 điểm phần trăm. Hai hướng mới chưa vượt các mốc đã lưu.');
bullet('S/SP cao hơn ba R mới theo điểm đỉnh nhưng dùng seed khác. Không lấy chênh lệch này để quy kết lợi ích cho ranking/PCA; cần R/S/SP chạy cùng bộ seed và cùng môi trường.');
p('Kết luận hiện tại: giữ Temporal-A làm tham chiếu; snippet ranking chưa cho thấy lợi ích so với mốc R cũ. PCA bù lại một phần giảm của S, nhưng chưa phục hồi mốc R. Các loss đã chạy đúng cấu hình, nên kết quả âm/nhỏ cần được giữ trong báo cáo.');

heading('7. Bước kiểm chứng tiếp theo');
bullet('Hoàn thiện R/S/SP theo cùng bộ seed, ưu tiên 234 rồi 3407 và 2026 như bộ lệnh đã chuẩn bị. Dùng output riêng cho từng run; không đổi nhiều cơ chế trong cùng một ablation.');
bullet('Lưu GPU thực, PyTorch/CUDA/cuDNN, commit + diff và hash CSV/feature. Giữ protocol checkpoint và evaluator giống nhau khi đối chiếu.');
bullet('Sau khi có kết quả ghép seed, báo mean/std và delta S−R, SP−S. Chỉ điều chỉnh margin/trọng số nếu có chẩn đoán hỗ trợ; tách việc đổi protocol validation thành nghiên cứu riêng.');
p('Ba R mới cùng ghi model_saved=outputs/temporal_a_seed3407/model.pth dù seed khác nhau. Log vẫn đọc được độc lập; nếu các run dùng cùng filesystem và chưa sao lưu, model có thể đã bị ghi đè. Run tiếp theo cần đổi cả tên log, model và checkpoint theo seed.');

heading('8. Ánh xạ triển khai và nguồn');
p('Baseline: src/ucf_train.py. Pooling/Conv1D/segment: experiments/topk_variants/topk_pooling.py. AIS: adaptive_instance_selection.py. TV: temporal_smoothness.py. Snippet ranking/PCA: snippet_pca_loss.py. Tích hợp loss, checkpoint và logging: train_ucf.py. Feature chung C/A: src/model.py.');
p('Tài liệu phương pháp trước: BAO_CAO_TONG_HOP_PHUONG_PHAP_TOPK_P100_T4_2026-09-24.md. Thiết kế S/SP: THIET_KE_SNIPPET_RANKING_PCA_2026-10-07.md. Lệnh ghép seed: LENH_KAGGLE_SNIPPET_RANKING_PCA.md. Chẩn đoán log mới: PHAN_TICH_LOG_MOI_2026-10-09.json.');

heading('Phụ lục A. Toàn bộ điểm số lịch sử');
p('Giữ đủ 31 run lịch sử, gồm các biến thể temporal bổ sung, baseline rerun, Dual-K và direct prototypes. Cột AUC2 lấy cùng lần đánh giá đạt AUC1 tốt nhất. Không dùng điểm bảng này để chọn một phương pháp “tốt nhất” trên nhiều GPU/seed chưa ghép cặp.');
table('Bảng A1. Các run lịch sử (%)', ['ID','Phương pháp','GPU đã ghi nhận','AUC1','AUC2','Epoch'], oldRuns.map(r=>[r.reportId,r.method.replace(' (phụ lục; không ghép Top-K)',''),r.gpu==='Chưa xác nhận'?'Chưa xác nhận':r.gpu,pct(r.peak.auc1),pct(r.peak.auc2),String(r.peak.epoch)]), [700,3520,1440,1320,1320,1060]);
heading('Phụ lục B. Truy vết từng log');
p('Mỗi ID dưới đây chỉ tới tên file trong logs/ và dòng AUC1 đạt đỉnh. Hash đầy đủ được giữ trong dữ liệu nguồn JSON; mọi hash được đối chiếu lại khi xây dựng báo cáo này.');
for(const r of allRuns) add('source',r.reportId+' · '+r.file+' · dòng '+r.peak.line+' · SHA256 '+r.sha256.slice(0,12)+'…');

const STYLE={preset:'standard_business_brief',header:'memo_masthead',page:{w:12240,h:15840,margin:1440,header:708,footer:708},width:9360,tableIndent:120,tableCellMargins:{top:80,bottom:80,start:120,end:120},overrides:{Title:{size:23,color:'0B2545',after:4},Subtitle:{size:12,color:'596675',after:12},Lead:{size:11,fill:'F4F6F9',after:8},TableBody:{size:10,line:1.0,after:1},TableHeader:{size:10,bold:true,line:1.0,after:1},Equation:{size:11,font:'Cambria Math',after:6},Source:{size:9,line:1.0,after:4},Caption:{size:9.5,color:'596675',before:4,after:4}}};
const esc=t=>String(t).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
const W='http://schemas.openxmlformats.org/wordprocessingml/2006/main';
const R='http://schemas.openxmlformats.org/officeDocument/2006/relationships';
const M='http://schemas.openxmlformats.org/officeDocument/2006/math';
const run=t=>'<w:r><w:t xml:space="preserve">'+esc(t)+'</w:t></w:r>';
function para(text,style='Normal',extra='') {return '<w:p><w:pPr><w:pStyle w:val="'+style+'"/>'+extra+'</w:pPr>'+run(text)+'</w:p>';}
function style(id,size,color='202830',before=0,after=6,line=264,bold=false,keep=false,font='Calibri') {
 return '<w:style w:type="paragraph" w:styleId="'+id+'"'+(id==='Normal'?' w:default="1"':'')+'><w:name w:val="'+id+'"/>'+(id!=='Normal'?'<w:basedOn w:val="Normal"/>':'')+'<w:pPr><w:spacing w:before="'+before*20+'" w:after="'+after*20+'" w:line="'+line+'" w:lineRule="auto"/><w:widowControl/>'+(keep?'<w:keepNext/>':'')+(id.startsWith('Heading')?'<w:outlineLvl w:val="'+(Number(id.slice(-1))-1)+'"/>':'')+'</w:pPr><w:rPr><w:rFonts w:ascii="'+font+'" w:hAnsi="'+font+'" w:eastAsia="'+font+'" w:cs="'+font+'"/><w:sz w:val="'+size*2+'"/><w:szCs w:val="'+size*2+'"/><w:color w:val="'+color+'"/>'+(bold?'<w:b/>':'')+'<w:lang w:val="vi-VN"/></w:rPr></w:style>';
}
const stylesXml='<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:styles xmlns:w="'+W+'"><w:docDefaults><w:rPrDefault><w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:eastAsia="Calibri" w:cs="Calibri"/><w:sz w:val="22"/><w:lang w:val="vi-VN"/></w:rPr></w:rPrDefault></w:docDefaults>'+[
style('Normal',11),style('Title',23,'0B2545',0,4,264,true,true),style('Subtitle',12,'596675',0,12,264,false,true),style('Heading1',16,'2E74B5',16,8,264,true,true),style('Heading2',13,'2E74B5',12,6,264,true,true),style('Heading3',12,'1F4D78',8,4,264,true,true),style('Lead',11,'202830',0,8,264,true),style('Bullet',11,'202830',0,8,280),style('TableBody',10,'202830',0,1,240),style('TableHeader',10,'202830',0,1,240,true),style('Equation',11,'202830',0,6,264,false,false,'Cambria Math'),style('Caption',9.5,'596675',4,4,240),style('Source',9,'596675',0,4,240),style('HeaderFooter',8,'596675',0,0,240)
].join('')+'</w:styles>';
function tableXml(block) {
 if(block.widths.reduce((a,b)=>a+b,0)!==STYLE.width) throw new Error('Table width mismatch '+block.caption);
 const borders=['top','left','bottom','right','insideH','insideV'].map(side=>'<w:'+side+' w:val="single" w:sz="4" w:color="D6DEE7"/>').join('');
 let xml='<w:tbl><w:tblPr><w:tblW w:w="9360" w:type="dxa"/><w:tblInd w:w="120" w:type="dxa"/><w:tblLayout w:type="fixed"/><w:tblBorders>'+borders+'</w:tblBorders><w:tblCellMar><w:top w:w="80" w:type="dxa"/><w:bottom w:w="80" w:type="dxa"/><w:start w:w="120" w:type="dxa"/><w:end w:w="120" w:type="dxa"/></w:tblCellMar></w:tblPr><w:tblGrid>'+block.widths.map(n=>'<w:gridCol w:w="'+n+'"/>').join('')+'</w:tblGrid>';
 for(const [index,row] of [block.headers,...block.rows].entries()) {
  if(row.length!==block.widths.length) throw new Error('Table columns mismatch');
  xml+='<w:tr><w:trPr><w:cantSplit/>'+(index===0?'<w:tblHeader/>':'')+'</w:trPr>';
  for(const [j,cell] of row.entries()) xml+='<w:tc><w:tcPr><w:tcW w:w="'+block.widths[j]+'" w:type="dxa"/><w:vAlign w:val="center"/>'+(index===0?'<w:shd w:fill="F2F4F7"/>':'')+'</w:tcPr>'+para(cell,index===0?'TableHeader':'TableBody',j>0?'<w:jc w:val="center"/>':'')+'</w:tc>';
  xml+='</w:tr>';
 }
 return xml+'</w:tbl>'+para('','Normal','<w:spacing w:before="0" w:after="40"/>');
}
let body='';
for(const block of blocks) {
 if(block.type==='table') body+=para(block.caption,'Caption','<w:keepNext/>')+tableXml(block);
 else if(block.type==='heading') body+=para(block.text,'Heading'+block.level);
 else if(block.type==='equation') body+='<w:p><w:pPr><w:pStyle w:val="Equation"/></w:pPr><m:oMath><m:r><m:rPr><m:sty m:val="p"/></m:rPr><m:t>'+esc(block.text)+'</m:t></m:r></m:oMath></w:p>';
 else if(block.type==='bullet') body+=para(block.text,'Bullet','<w:numPr><w:ilvl w:val="0"/><w:numId w:val="1"/></w:numPr>');
 else body+=para(block.text,({title:'Title',subtitle:'Subtitle',lead:'Lead',caption:'Caption',source:'Source'})[block.type]??'Normal',block.type==='lead'?'<w:shd w:fill="F4F6F9"/>':'');
}
const sect='<w:sectPr><w:headerReference w:type="default" r:id="rHeader"/><w:footerReference w:type="default" r:id="rFooter"/><w:pgSz w:w="12240" w:h="15840"/><w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440" w:header="708" w:footer="708" w:gutter="0"/></w:sectPr>';
const documentXml='<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:document xmlns:w="'+W+'" xmlns:r="'+R+'" xmlns:m="'+M+'"><w:body>'+body+sect+'</w:body></w:document>';
const numberingXml='<?xml version="1.0" encoding="UTF-8"?><w:numbering xmlns:w="'+W+'"><w:abstractNum w:abstractNumId="1"><w:multiLevelType w:val="singleLevel"/><w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="bullet"/><w:lvlText w:val="•"/><w:lvlJc w:val="left"/><w:pPr><w:tabs><w:tab w:val="num" w:pos="720"/></w:tabs><w:ind w:left="720" w:hanging="360"/></w:pPr><w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri"/></w:rPr></w:lvl></w:abstractNum><w:num w:numId="1"><w:abstractNumId w:val="1"/></w:num></w:numbering>';
const headerXml='<?xml version="1.0" encoding="UTF-8"?><w:hdr xmlns:w="'+W+'">'+para('VadCLIP · Phương pháp và kết quả thí nghiệm','HeaderFooter')+'</w:hdr>';
const footerXml='<?xml version="1.0" encoding="UTF-8"?><w:ftr xmlns:w="'+W+'"><w:p><w:pPr><w:pStyle w:val="HeaderFooter"/><w:jc w:val="right"/></w:pPr>'+run('Trang ')+'<w:fldSimple w:instr="PAGE">'+run('1')+'</w:fldSimple></w:p></w:ftr>';
const relType='http://schemas.openxmlformats.org/officeDocument/2006/relationships/';
const parts={
 '[Content_Types].xml':'<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/>'+[['/word/document.xml','document.main'],['/word/styles.xml','styles'],['/word/numbering.xml','numbering'],['/word/header1.xml','header'],['/word/footer1.xml','footer'],['/word/settings.xml','settings']].map(([part,type])=>'<Override PartName="'+part+'" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.'+type+'+xml"/>').join('')+'<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/></Types>',
 '_rels/.rels':'<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rDocument" Type="'+relType+'officeDocument" Target="word/document.xml"/><Relationship Id="rCore" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/></Relationships>',
 'word/_rels/document.xml.rels':'<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'+[['rStyles','styles','styles.xml'],['rNumbering','numbering','numbering.xml'],['rHeader','header','header1.xml'],['rFooter','footer','footer1.xml'],['rSettings','settings','settings.xml']].map(([id,type,target])=>'<Relationship Id="'+id+'" Type="'+relType+type+'" Target="'+target+'"/>').join('')+'</Relationships>',
 'word/document.xml':documentXml,'word/styles.xml':stylesXml,'word/numbering.xml':numberingXml,'word/header1.xml':headerXml,'word/footer1.xml':footerXml,
 'word/settings.xml':'<?xml version="1.0" encoding="UTF-8"?><w:settings xmlns:w="'+W+'"><w:zoom w:percent="100"/><w:defaultTabStop w:val="720"/><w:updateFields w:val="true"/><w:compat><w:compatSetting w:name="compatibilityMode" w:uri="http://schemas.microsoft.com/office/word" w:val="15"/></w:compat></w:settings>',
 'docProps/core.xml':'<?xml version="1.0" encoding="UTF-8"?><cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"><dc:title>Báo cáo tổng hợp phương pháp và kết quả VadCLIP</dc:title><dc:creator>Tran Nhat Minh</dc:creator><dc:description>standard_business_brief; memo_masthead; source-aligned log metrics, 09/10/2026</dc:description><dcterms:created xsi:type="dcterms:W3CDTF">2026-10-09T00:00:00Z</dcterms:created></cp:coreProperties>'
};
const crcTable=Array.from({length:256},(_,n)=>{let c=n;for(let k=0;k<8;k++)c=(c&1)?0xedb88320^(c>>>1):c>>>1;return c>>>0;});
function crc32(bytes) {let crc=0xffffffff;for(const byte of bytes)crc=crcTable[(crc^byte)&255]^(crc>>>8);return(crc^0xffffffff)>>>0;}
function zip(files) {
 const local=[],central=[];let offset=0;
 const dosDate=((2026-1980)<<9)|(10<<5)|9;
 for(const [name,content] of Object.entries(files)) {
  const n=Buffer.from(name,'utf8'),data=Buffer.from(content,'utf8'),compressed=zlib.deflateRawSync(data),crc=crc32(data);
  const h=Buffer.alloc(30);h.writeUInt32LE(0x04034b50,0);h.writeUInt16LE(20,4);h.writeUInt16LE(0x800,6);h.writeUInt16LE(8,8);h.writeUInt32LE(crc,14);h.writeUInt32LE(compressed.length,18);h.writeUInt32LE(data.length,22);h.writeUInt16LE(n.length,26);
  const c=Buffer.alloc(46);c.writeUInt32LE(0x02014b50,0);c.writeUInt16LE(20,4);c.writeUInt16LE(20,6);c.writeUInt16LE(0x800,8);c.writeUInt16LE(8,10);c.writeUInt32LE(crc,16);c.writeUInt32LE(compressed.length,20);c.writeUInt32LE(data.length,24);c.writeUInt16LE(n.length,28);c.writeUInt32LE(offset,42);
  h.writeUInt16LE(dosDate,12);c.writeUInt16LE(dosDate,14);
  local.push(h,n,compressed);central.push(c,n);offset+=h.length+n.length+compressed.length;
 }
 const cent=Buffer.concat(central),end=Buffer.alloc(22);end.writeUInt32LE(0x06054b50,0);end.writeUInt16LE(Object.keys(files).length,8);end.writeUInt16LE(Object.keys(files).length,10);end.writeUInt32LE(cent.length,12);end.writeUInt32LE(offset,16);
 return Buffer.concat([...local,cent,end]);
}
function markdown(list) {
 const lines=[];
 for(const block of list) {
  if(block.type==='table') {lines.push('**'+block.caption+'**','', '| '+block.headers.join(' | ')+' |','| '+block.headers.map(()=> '---').join(' | ')+' |',...block.rows.map(row=>'| '+row.join(' | ')+' |'),'');}
  else if(block.type==='title') lines.push('# '+block.text,'');
  else if(block.type==='heading') lines.push('#'.repeat(block.level+1)+' '+block.text,'');
  else if(block.type==='bullet') lines.push('- '+block.text,'');
  else if(block.type==='equation') lines.push('```text',block.text,'```','');
  else if(block.type==='subtitle'||block.type==='lead') lines.push('**'+block.text+'**','');
  else lines.push(block.text,'');
 }
 return lines.join('\n');
}
const md=markdown(blocks);
await fs.writeFile(path.join(OUT,STEM+'.md'),md,'utf8');
await fs.writeFile(path.join(OUT,STEM+'.docx'),zip(parts));
await fs.writeFile(path.join(OUT,STEM+'_DATA.json'),JSON.stringify({date:'2026-10-09',preset:STYLE,sourceFiles:allRuns.map(r=>({id:r.reportId,file:r.file,sha256:r.sha256,peak:r.peak,gpu:r.gpu,seed:r.seed_effective??r.seed_logged??null})),blocks,checks:{logCount:allRuns.length,auc1Count:allRuns.length*120,allLogHashesVerified:true,allPeakMetricsAligned:true}},null,2),'utf8');
// Repair the previous text report, whose PowerShell stdin encoding lost Vietnamese.
await fs.writeFile(path.join(OUT,'PHAN_TICH_LOG_MOI_2026-10-09.md'),'# Phân tích log mới — 09/10/2026\n\nBản tổng hợp đã được cập nhật với đầy đủ phương pháp, điểm số, diễn biến từng epoch và chẩn đoán loss.\n\nXem ['+STEM+'.md]('+STEM+'.md) hoặc bản Word cùng tên. Dữ liệu truy vết riêng của 5 log mới được giữ trong [PHAN_TICH_LOG_MOI_2026-10-09.json](PHAN_TICH_LOG_MOI_2026-10-09.json).\n','utf8');
export const result={docx:path.join(OUT,STEM+'.docx'),markdown:path.join(OUT,STEM+'.md'),data:path.join(OUT,STEM+'_DATA.json'),logs:allRuns.length,auc1Evaluations:allRuns.length*120,tables:blocks.filter(b=>b.type==='table').length,paragraphBlocks:blocks.length};
