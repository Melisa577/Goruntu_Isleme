"""Create a Turkish report only from actual evaluation files, never dummy metrics."""
from pathlib import Path
import json,re,math,xml.sax.saxutils as sx,zipfile
import numpy as np
import pandas as pd
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Image,PageBreak,KeepTogether
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
import matplotlib
from PIL import Image as PILImage
from analysis_pipeline import OUT,load,metrics

def report(student_number,second_commit,discussion_notes=''):
    assert re.fullmatch(r'\d{5,20}',student_number) and student_number.endswith('12902'),'Öğrenci numarasını eksiksiz giriniz.'
    assert re.fullmatch(r'[0-9a-fA-F]{7,40}',second_commit),'İkinci gerçek commit hash gerekli.'
    d=load('split.csv');m=load('metrics.csv');s=load('segmentation_summary.csv');sel=load('selection.csv')
    cfg=json.loads((OUT/'config.json').read_text());delivery=json.loads((OUT/'delivery.json').read_text())
    assert second_commit!=delivery['first_commit'],'İki ayrı commit gerekli.'
    delivery['second_commit']=second_commit;(OUT/'delivery.json').write_text(json.dumps(delivery,indent=2))
    colorset={'navy':colors.HexColor('#17324c'),'blue':colors.HexColor('#1b6980'),'muted':colors.HexColor('#576b78'),'pale':colors.HexColor('#e8eff3')}
    fonts=Path(matplotlib.get_data_path())/'fonts'/'ttf'
    pdfmetrics.registerFont(TTFont('DejaVu',str(fonts/'DejaVuSans.ttf')))
    pdfmetrics.registerFont(TTFont('DejaVuBold',str(fonts/'DejaVuSans-Bold.ttf')))
    style=ParagraphStyle('normal',fontName='DejaVu',fontSize=9.3,leading=14,spaceAfter=6,textColor=colorset['navy'])
    small=ParagraphStyle('small',parent=style,fontSize=7.5,leading=10,spaceAfter=3)
    h1=ParagraphStyle('h1',parent=style,fontName='DejaVuBold',fontSize=17,leading=22,spaceAfter=11,textColor=colorset['blue'])
    h2=ParagraphStyle('h2',parent=style,fontName='DejaVuBold',fontSize=11.5,leading=15,spaceBefore=5,spaceAfter=5)
    title=ParagraphStyle('title',parent=h1,fontSize=25,leading=32,alignment=TA_CENTER)
    story=[];table_no=0;fig_no=0
    def p(t):story.append(Paragraph(sx.escape(str(t)),style))
    def sub(t):story.append(Paragraph(sx.escape(t),h2))
    def head(t):story.append(Paragraph(sx.escape(t),h1))
    def page():story.append(PageBreak())
    def fmt(v):
        if pd.isna(v):return 'NA'
        if isinstance(v,(float,np.floating)):return f'{v:.3f}'
        return str(v)
    def table(rows,cols,caption,widths=None):
        nonlocal table_no
        table_no+=1
        sub(f'Tablo {table_no}. {caption}')
        values=[[Paragraph(sx.escape(str(c)),small) for c in cols]]+[[Paragraph(sx.escape(fmt(v)),small) for v in row] for row in rows]
        t=Table(values,colWidths=widths,repeatRows=1,hAlign='LEFT')
        t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colorset['pale']),('LINEBELOW',(0,0),(-1,0),.8,colorset['blue']),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#f5f8fa')]),('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),4),('RIGHTPADDING',(0,0),(-1,-1),4),('TOPPADDING',(0,0),(-1,-1),3),('BOTTOMPADDING',(0,0),(-1,-1),3)]))
        story.append(t);story.append(Spacer(1,7))
    def img(name,caption,maxh=185):
        nonlocal fig_no
        path=OUT/'figures'/name
        if not path.exists():return
        with PILImage.open(path) as a:w,h=a.size
        factor=min(490/w,maxh/h);story.append(Image(str(path),w*factor,h*factor));fig_no+=1
        story.append(Paragraph(sx.escape(f'Şekil {fig_no}. {caption}'),small))
    def mr(method,exp,split='test'):
        return m[(m.method==method)&(m.experiment==exp)&(m.split==split)].iloc[0]
    def seg(method,split='test',ref='ST',sequence='all'):
        return s[(s.method==method)&(s.split==split)&(s.pixel_reference==ref)&(s.sequence.astype(str)==sequence)].iloc[0]
    # Cover and concise summary
    story.append(Spacer(1,50));story.append(Paragraph('ÜSKÜDAR ÜNİVERSİTESİ<br/>GÖRÜNTÜ İŞLEME • FİNAL PROJESİ',title))
    story.append(Spacer(1,28));story.append(Paragraph('Klasik segmentasyon ve U-Net ile çekirdeklerden görüntü sekansını belirleme',title))
    story.append(Spacer(1,40))
    p('Hazırlayan: Melisa Lotfi Azar | Öğrenci No: '+student_number)
    p('Öğretim üyesi: Gökalp Tulum | 2026–2027 Güz Dönemi')
    p('GitHub: '+delivery['github_url']);p('Tahmin kilidi commit: '+delivery['first_commit']);p('Test değerlendirme commit: '+second_commit)
    sub('Özet')
    a,b=mr('A','D15'),mr('B','D15')
    p(f'Fluo-N2DH-GOWT1 arşivinde iki sekans, aynı zaman bloklarıyla incelendi. Klasik yöntem ve sıfırdan eğitilen U-Net maskelerinden ortak ölçüler çıkarıldı. Birincil test sonucu D15 dengeli doğruluğu A={fmt(a.balanced_accuracy)}, B={fmt(b.balanced_accuracy)}; F1 A={fmt(a.f1)}, B={fmt(b.f1)}. Sonuçlar yalnızca bu iki kayıt için sekans kimliğini tanımlar, biyolojik veya cihaz tanısı değildir.')
    page()
    head('1. Amaç, veri ve bölünme')
    p('Araştırma sorusu: Tek bir çekirdeğin yoğunluk, şekil ve dokusu, ait olduğu 01/02 sekansını ayırt edebilir mi? Aynı karedeki çekirdekleri birleştirmek kararı iyileştirir mi? 01 sınıf 0, 02 sınıf 1 olarak kodlandı.')
    p('1024×1024 TIFF görüntüleri, ST (bilgisayar destekli segmentasyon), GT/SEG (insan anotasyonu) ve GT/TRA (iz kimlikleri) birlikte envanterlendi. Eğitim arşivindeki iki kayıt kullanıldı; yarışmanın ayrı test arşivi kullanılmadı. Seed=12902+2026=14928. Bölünme yama ve nesne çıkarmadan önce yapıldı.')
    q=d.groupby(['sequence','split']).agg(kare=('frame','size'),ST=('st','sum'),GT=('gt','sum'),TRA=('tra','sum'),çekirdek=('tra_count','sum')).reset_index()
    table(q.values.tolist(),['Sekans','Grup','Kare','ST','GT','TRA','TRA gözlem'],'Veri envanteri')
    p('Test 000–016, doğrulama 022–037, geliştirme 043–091. Tamponlar 017–021 ve 038–042. Toplam 34 test, 32 doğrulama, 98 geliştirme, 20 tampon.')
    tr=load('track_overlap.csv');table(tr[['sequence','split_1','split_2','n_1','n_2','overlap','fraction_of_second']].values.tolist(),['Sekans','Grup 1','Grup 2','İz 1','İz 2','Ortak','Oran'],'TRA iz kesişimleri')
    p('Aynı iz tekrar görünebilir; beş karelik tampon iz bağımsızlığını garanti etmez. Sınıflar iki kayıt olduğundan yeni sekanslara genelleme iddiası yoktur.')
    page()
    head('2. Araştırma tasarımı ve klasik yöntem')
    sub('Vizeye göre devamlılık')
    p('Vize çalışmasında Pipeline 1 (orijinal gri görüntü, sabit eşik 25, eliptik 3×3 opening ardından closing, 8 komşuluk, en az 50 piksel) validation MAE=1,80 ile seçilmişti. Bağımsız vize testinde MAE 13,67 idi; bu finalde farklı zaman blokları nedeniyle vize ve final ölçütleri doğrudan karşılaştırılamaz.')
    o=d[d.midterm_group.notna()].groupby(['sequence','midterm_group','split']).size().reset_index(name='n')
    table(o.values.tolist(),['Sekans','Vize grubu','Final grubu','n'],'Vize-final kare örtüşmesi')
    p('Klasik yöntem aynen korundu. B yönteminin U-Net çıktısına da aynı opening/closing ve alan filtresi uygulandı. Her iki yöntemde sınır nesneleri korundu ve işaretlendi. Watershed uygulanmadı; olası birleşme ve parçalanmalar hata analizinde kaydedildi. Parametreler sekans etiketine veya teste göre değiştirilmedi.')
    sub('Ortak akış')
    table([['Ham kare','A: x>25','B: U-Net olasılık ≥0,50'],['İkili maske','Opening → closing','Opening → closing'],['Nesne kaydı','8 komşuluk / alan≥50','8 komşuluk / alan≥50'],['Öznitelik','A tablosu','B tablosu'],['Karar','A geliştirme merkezleri','B geliştirme merkezleri']],['Aşama','Klasik','U-Net'],'İki paralel işlem hattı')
    p('Her yöntem kendi maskesinden ve geliştirme verisinden ölçüm/merkez üretir. Dosya adı, sekans kodu, zaman ve koordinatlar tahmin girdisi değildir.')
    page()
    head('3. U-Net eğitimi ve model seçimi')
    u=cfg['unet_training']
    p('Öğretim elemanının UNet_Starter_v2 kodundan tek kanallı dört seviyeli U-Net kullanıldı. Kanal sayıları 16, 32, 64, 128; darboğaz 256. 256×256 örtüşmeyen yamalar tam kareye birleştirildi. Geliştirmede 1.568, doğrulamada 512 yama. ST>0 ikili hedef; GT/SEG eğitimde yoktur.')
    p(f'Adam lr=0,001; BCEWithLogits + Dice kaybı; batch={u["batch"]}; en fazla {u["max_epochs"]} epoch; patience=5. Donanım: {u.get("gpu",u["device"])}. Eğitim süresi {u["seconds"]:.1f} sn. Seçilen epoch {u["best_epoch"]}, ST doğrulama Dice {u["val_dice"]:.4f}. Geliştirme normalizasyon sınırları {u["lo"]}–{u["hi"]}.')
    img('training_curves.png','Eğitim/doğrulama kayıp ve Dice eğrileri.',230)
    p('Model, doğrulama ST Dice ortalaması en yüksek epoch ile seçildi. Bu değer uzman GT test sonucu değildir. Test maskeleri eğitim veya model seçiminde kullanılmadı. Tahmin sigmoid ≥0,50 ile üretildi, birleşmiş karede nesne etiketlendi.')
    page()
    head('4. Segmentasyon ve sayım')
    scope=load('annotation_scope.csv');q=scope.groupby(['sequence','split']).agg(GT=('GT_exists','sum'),tam_GT=('GT_full','sum')).reset_index()
    table(q.values.tolist(),['Sekans','Grup','GT mevcut','Tam GT'],'GT kapsam kontrolü (TRA ile bire bir örtüşme)')
    p('GT/SEG etiketleri ve TRA işaretleri bire bir karşılık geliyorsa ve tam sayı kapsamı varsa kare GT metriği hesaplandı. Kısmi GT arka plan kabul edilmedi; testte tam GT bulunmadığından GT tam kare Dice/IoU NA. ST karşılaştırması yardımcı referanstır, sayım için TRA kullanılır.')
    q=s[(s.split=='test')&(s.pixel_reference=='ST')]
    table(q[['method','sequence','n_pixel','n_count','dice','iou','MAE','RMSE','ms_per_frame']].values.tolist(),['Yöntem','Sekans','n piksel','n sayım','Dice ST','IoU ST','MAE TRA','RMSE','ms'],'Test segmentasyon ve sayım',widths=[40,45,47,47,63,56,63,55,63])
    q=s[(s.split=='test')&(s.pixel_reference=='GT')];table(q[['method','sequence','n_pixel','dice','iou','bias','exact_rate']].values.tolist(),['Yöntem','Sekans','n GT','Dice GT','IoU GT','Yanlılık TRA','Tam oran TRA'],'Uzman GT ve sayım ayrımı')
    p('Dice=2TP/(2TP+FP+FN), IoU=TP/(TP+FP+FN). MAE=ort(|e|), RMSE=√ort(e²), e=tahmin−TRA sayısı; yanlılık=ort(e). Süre ön işleme/tahmin/son işlem dahil, eğitim hariç.')
    page()
    head('5. Görsel segmentasyon ve zamansal sayım')
    img('masks_01.png','Sekans 01, aynı ölçekte ham, ST, A/B önce ve sonra.',190)
    img('masks_02.png','Sekans 02, aynı ölçekte ham, ST, A/B önce ve sonra.',190)
    img('test_count_curves.png','Testte kareye göre gerçek (TRA) ve tahminî çekirdek sayıları.',190)
    px=load('pixel_metrics.csv')
    q=px[(px.reference=='ST')&(px.split=='val')].groupby(['method','stage']).dice.mean()
    p('Son işlem kontrolü, doğrulama ST Dice önce/sonra: '+', '.join(f'{k[0]}-{k[1]}={v:.3f}' for k,v in q.items())+'. Dice azalıyorsa temizliğin gerçek çekirdek piksellerini de kaldırmış olabileceği göz önünde bulundurulmalıdır.')
    page()
    head('6. Öznitelik tanımları I: yoğunluk ve şekil')
    p('Her satır tek bir maskeli çekirdektir. Yoğunluklar ham görüntüden, yalnızca maskenin içinden; geometri skimage regionprops ile ölçülür. Sınır kutusu arka planı dahil edilmez. Ham ortak aralık geliştirmeden: '+str(cfg['intensity_range'])+'.')
    table([
        ['Ortalama','Σx/n','Ham yoğunluk'],['Medyan','50. yüzdelik','Ham yoğunluk'],['Std','√(Σ(x−μ)²/n)','Ham yoğunluk'],['Minimum','min(x)','Ham yoğunluk'],['Maksimum','max(x)','Ham yoğunluk'],['Çarpıklık','Düzeltilmiş standart 3. moment','Boyutsuz'],['Basıklık','Düzeltilmiş excess kurtosis','Boyutsuz'],['Entropi','−Σp log₂p; 256 kutu','bit'],['Alan','Maskeli piksel sayısı','px²'],['Çevre','regionprops.perimeter','px'],['Dairesellik','4πA/P²','Boyutsuz'],['Dış merkezlik','√(1−b²/a²)','Boyutsuz'],['Doluluk','A/dışbükey zarf alanı','Boyutsuz'],['Büyük eksen','İkinci moment elipsi, major','px'],['Küçük eksen','İkinci moment elipsi, minor','px'],['Eksen oranı','Major/minor','Boyutsuz']],['Ölçü','Tanım / formül','Birim'],'16 yoğunluk ve şekil ölçüsü')
    p('Sıfır paydada NA; piksel, kare özeti, z puanı için ddof=0. Çarpıklık bias=False, basıklık fisher=True, bias=False; sabit yoğunlukta tanımsız değerler NA.')
    page()
    head('7. Öznitelik tanımları II: doku ve GLCM')
    p('q=min(L−1, floor(Lx)); x geliştirme ortak aralığına kırpılıp [0,1] ölçeğine alınır. İki ucu da maskenin içinde olan çiftler sayılır; matris P=(C+Cᵀ)/Σ(C+Cᵀ). 0°,45°,90°,135° yönleri ayrı hesaplanır ve geçerli yön ortalaması kullanılır.')
    table([['Kontrast','Σ(i−j)²pᵢⱼ'],['Farklılık','Σ|i−j|pᵢⱼ'],['Homojenlik','Σpᵢⱼ/(1+(i−j)²)'],['Enerji','√Σpᵢⱼ²'],['ASM','Σpᵢⱼ²'],['Korelasyon','Σ(i−μᵢ)(j−μⱼ)pᵢⱼ/(σᵢσⱼ)'],['Ortak entropi','−Σpᵢⱼ log₂ pᵢⱼ'],['Maks. olasılık','max(pᵢⱼ)']],['Ölçü','Formül'],'Sekiz ikinci derece doku ölçüsü')
    q=load('glcm_summary.csv');table(q.values.tolist(),['Yöntem','L','d','Kontrast','Homojenlik','Geçerli','Toplam'],'Geliştirme GLCM çapraz deneyi')
    p('Ana deneylerde ortak L=32, d=1 kullanıldı. L ve mesafe değişimi kuantalama/komşu farklarını değiştirir; yüksek kontrast tek başına sınıflandırma başarısı değildir. Geçerli çift yoksa NA; sabit GLCM korelasyonu NA. D15 için sabit çekirdeğin sekiz doku ölçüsü NA.')
    page()
    head('8. Öznitelik seçimi ve dağılımlar')
    p('Geliştirme sınıf bazlı geçerli n, ortalama, örnek ss ve medyan kaydedildi. Tamamen eksik/sabit sütunlar elendi. Eksikler ortak geliştirme medyanı ile dolduruldu. Fisher=(μ₁−μ₀)²/(s₁²+s₀²+10⁻¹²); Cohen d=(μ₁−μ₀)/s_p, birleşik örnek sapması. Mutlak Spearman ≥0,90 olan sütunlar ertelendi; gerektiğinde geri eklendi. z=(x−μ)/σ; yalnız geliştirme istatistiği kullanıldı.')
    for method in ['A','B']:
        q=sel[(sel.method==method)&(sel.scope=='cell_raw')].sort_values('fisher_rank').head(10)
        table(q[['feature','mean0','sd0','mean1','sd1','fisher','cohen_d','selection_rank']].values.tolist(),['Özellik','01 ort','01 ss','02 ort','02 ss','Fisher','Cohen d','Seç. sıra'],f'{method} ilk 10 Fisher özelliği')
        chosen=sel[(sel.method==method)&(sel.scope=='cell_raw')&(sel.top10==True)].sort_values('selection_rank')
        p(method+' seçilen 10: '+', '.join(chosen.feature))
    p('24 özellik için tüm istatistikler ve 72 kare özelliğinin ayrı seçimi selection.csv dosyasındadır. Ardışık gözlemler bağımsız biyolojik örnekler olarak yorumlanmadı.')
    page()
    head('9. Sınıf dağılımı ve korelasyon')
    img('distributions_A.png','A geliştirme: yoğunluk, alan, kontrast histogram ve kutu grafikleri.',157)
    img('distributions_B.png','B geliştirme: aynı ölçüler ve sınıflar.',157)
    img('scatter_A.png','A geliştirme: yoğunluk–alan saçılımı.',124)
    img('scatter_B.png','B geliştirme: yoğunluk–alan saçılımı.',124)
    p('Dağılımlar örtüşebilir; tek ölçüdeki ayrışma, iki ölçünün birlikte sağladığı ayrımı garanti etmez. Korelasyon ve sıralama grafikleri sonraki sayfadadır.')
    page()
    head('10. Tekrar ve seçimin görsel analizi')
    img('correlation_A.png','A Spearman korelasyonu.',185)
    img('correlation_B.png','B Spearman korelasyonu.',185)
    img('ranking_A.png','A ilk 10 Fisher puanı.',115)
    img('ranking_B.png','B ilk 10 Fisher puanı.',115)
    page()
    head('11. Sınıflandırma tasarımı ve A sonuçları')
    p('D01–D10 en yakın Öklid merkezi, eşitlik 0. D11 en yüksek Fisher özelliğinde sınıf ortalamalarının orta noktası; yön geliştirme ile belirlenir. D12 doğrulama çoğunluk oyu dengeli doğruluğu ile D08–D10 seçimi (eşitlikte az özellik). D13 24×3 özet, D14 seçilmiş 10 kare özelliği. D15 şekil ve çekirdek içi normalize doku; D16 D15 oyu.')
    q=m[m.method=='A'];rows=[]
    for e in sorted(q.experiment.unique()):
        a=mr('A',e,'val');b=mr('A',e,'test')
        rows.append([e,a.unit,a.dimension,f'{a.n0}/{a.n1}',a.balanced_accuracy,a.f1,f'{b.n0}/{b.n1}',b.balanced_accuracy,b.f1,b.coverage])
    table(rows,['Deney','Birim','Boyut','Val n0/n1','Val BA','Val F1','Test n0/n1','Test BA','Test F1','Kapsam'],'A için 16 ana deney',widths=[40,42,37,66,48,48,67,49,49,49])
    p('BA=(duyarlılık₀+duyarlılık₁)/2; sınıf 1 pozitif. Karar yok, doğruluk ve gerçek sınıf duyarlılığında hatadır. Tüm doğruluk, kesinlik, duyarlılık ve matris hücreleri metrics.csv dosyasındadır.')
    page()
    head('12. B sonuçları ve çekirdek–kare ayrımı')
    q=m[m.method=='B'];rows=[]
    for e in sorted(q.experiment.unique()):
        a=mr('B',e,'val');b=mr('B',e,'test')
        rows.append([e,a.unit,a.dimension,f'{a.n0}/{a.n1}',a.balanced_accuracy,a.f1,f'{b.n0}/{b.n1}',b.balanced_accuracy,b.f1,b.coverage])
    table(rows,['Deney','Birim','Boyut','Val n0/n1','Val BA','Val F1','Test n0/n1','Test BA','Test F1','Kapsam'],'B için 16 ana deney',widths=[40,42,37,66,48,48,67,49,49,49])
    for method in ['A','B']:
        a,b,c,e=(mr(method,x) for x in ['D07','D12','D13','D14'])
        p(f'{method}: D07 tek çekirdek BA={fmt(a.balanced_accuracy)}. D12 oy={fmt(b.balanced_accuracy)}, D13 özet={fmt(c.balanced_accuracy)}, D14 seçilmiş özet={fmt(e.balanced_accuracy)}. D12 seçimi {cfg["D12_choice"][method]}. Çekirdek ve kare örnek sayıları farklıdır.')
    page()
    head('13. D15/D16 ve karışıklık matrisleri')
    rows=[]
    for method in ['A','B']:
        for sp in ['val','test']:
            a,b,c=(mr(method,x,sp) for x in ['D06','D07','D15'])
            rows.append([method,sp,a.balanced_accuracy,a.f1,b.balanced_accuracy,b.f1,c.balanced_accuracy,c.f1,100*(c.balanced_accuracy-a.balanced_accuracy),100*(b.balanced_accuracy-a.balanced_accuracy)])
    table(rows,['Yön.','Grup','D06 BA','D06 F1','D07 BA','D07 F1','D15 BA','D15 F1','Δ15−06 pp','Δ07−06 pp'],'Aynı hücrelerde parlaklık kontrolü',widths=[36,39,52,52,52,52,52,52,60,60])
    p('D15 her çekirdekte yalnız maskeli piksellerin min/max değerleri ile normalize doku çıkarır; m ve M modele verilmez. Geometri D06 ile aynıdır. D07−D06 birinci derece yoğunluk katkısını, D15−D06 çekirdek içi normalizasyon etkisini ayırır.')
    cs=load('cells.csv');p('Sabit çekirdek sayıları: '+', '.join(f'{k[0]}/{k[1]}={int(v)}' for k,v in cs.groupby(['method','split']).constant_cell.sum().items())+'.')
    img('confusion_matrices.png','Test karışıklık matrisleri, satır gerçek/sütun tahmin; yok = karar yok.',220)
    pred=load('predictions.csv')
    for method in ['A','B']:
        a,b=mr(method,'D12'),mr(method,'D16');p(f'{method}: D12 BA/F1 {fmt(a.balanced_accuracy)}/{fmt(a.f1)}, D16 {fmt(b.balanced_accuracy)}/{fmt(b.f1)}.')
        r=pred[(pred.method==method)&(pred.experiment=='D16')&(pred.split=='test')].iloc[0]
        p(f'Örnek {r.sequence}/t{int(r.frame):03}: n₀={int(r.n0)}, n₁={int(r.n1)}, ort. d₀={fmt(r.d0)}, d₁={fmt(r.d1)}, karar={int(r.prediction)}, gerekçe={r.reason}. D16 yeni model değil, yalnız D15 oyudur.')
    page()
    head('14. Üç kontrol incelemesi')
    q=load('visual_control.csv')
    rows=q[['visual_id','sequence','frame','label','human_prediction','A_D12','B_D12']].values.tolist()
    table(rows,['Görsel','Sekans','Kare','Gerçek','İnsan','A-D12','B-D12'],'Kör görsel tahmin')
    p('Görsel tahmin doğruluğu '+fmt((q.human_prediction==q.label).mean())+'; A-D12 '+fmt((q.A_D12==q.label).mean())+'; B-D12 '+fmt((q.B_D12==q.label).mean())+'. Bu on kare kişisel gözlemdir; kapsamlı bir insan performansı çalışması değildir.')
    pr=load('preprocessing_control.csv')
    table(pr[['method','variant','split','balanced_accuracy','f1']].values.tolist(),['Yöntem','Sürüm','Grup','BA','F1'],'D07 sabit maskelerle ön işleme')
    p('Min–maks kare bazında; CLAHE uint8 dönüşümü, clipLimit=2.0, tileGridSize=(8,8), ardından [0,1]. Her sürümde öznitelik ve geliştirme merkezleri yeniden oluşturuldu.')
    page()
    head('15. Sınır hatası ve hata galerisi')
    try:b=load('boundary_errors.csv')
    except pd.errors.EmptyDataError:b=pd.DataFrame()
    if len(b):
        cols=['area_abs_error','perimeter_abs_error','circularity_abs_error','mean_abs_error','contrast_abs_error','entropy_abs_error']
        q=b.groupby(['method','split'])[cols].mean().reset_index();table(q.values.tolist(),['Yöntem','Grup','Alan','Çevre','Daires.','Ort.','Kontrast','Entropi'],'A ve B ortak GT nesnelerinde mutlak fark')
    else:p('GT ile her iki yöntemde de IoU≥0,50 ortak nesne bulunmadı; sınır farkları NA.')
    err=load('error_counts.csv');q=err[err.split=='test'].groupby('method')[['merges','splits','unmatched_pred','unmatched_ref']].sum().reset_index()
    table(q.values.tolist(),['Yöntem','Birleşme','Parçalanma','Ek/eşleşmeyen','Kaçırılan/eşleşmeyen'],'ST yardımcı referanslı hata sayıları')
    p('Kısmi GT ile eşleşmeyen tahminler kesin yanlış pozitif olarak yorumlanamaz. IoU≥0,50 eşleşmeleri azalan sırada, bire bir atanmıştır. Bütün nesne eşleşmeleri gt_matches.csv ve boundary_errors.csv dosyalarında.')
    gallery=[]
    for name,tr in [('merge','Birleşme'),('split','Parçalanma'),('extra','Eşleşmeyen tahmin'),('miss','Eşleşmeyen referans'),('wrong','Yanlış D07')]:
        row=[]
        for method in ['A','B']:
            fname=f'wrong_{method}.png' if name=='wrong' else f'error_{method}_{name}.png'
            path=OUT/'figures'/fname
            if path.exists():
                with PILImage.open(path) as im:w,h=im.size
                factor=min(238/w,63/h)
                row.append([Image(str(path),w*factor,h*factor),Paragraph(sx.escape(f'{method}: {tr}'),small)])
            else:row.append(Paragraph(sx.escape(f'{method}: {tr} — gözlenmedi'),small))
        gallery.append(row)
    story.append(Table(gallery,colWidths=[250,250]))
    p('Birleşmenin olası nedeni temas eden çekirdekler; parçalanmanın nedeni düşük sinyal/ayrık tahmin; eşleşmeyen tahminlerin nedeni arka plan veya maske farkı; kaçırmanın nedeni zayıf sinyal veya alan filtresi olabilir. Bunlar hipotezdir; GT kısmi olduğu için ST ile kesin biyolojik doğruluk iddiası yoktur.')
    page()
    head('16. Tartışma ve sınırlılıklar')
    aa,bb=seg('A'),seg('B')
    p(f'ST test Dice A={fmt(aa.dice)}, B={fmt(bb.dice)}; TRA MAE A={fmt(aa.MAE)}, B={fmt(bb.MAE)}. Dice bakımından daha yüksek ve MAE bakımından daha düşük yöntemler aynı olmak zorunda değildir. D15 BA A={fmt(mr("A","D15").balanced_accuracy)}, B={fmt(mr("B","D15").balanced_accuracy)}. Piksel ve sınıflandırma ölçütleri farklı hedefleri ölçer; daha iyi sınırlar otomatik olarak daha iyi sekans ayrımı sağlamaz.')
    co=load('count_metrics.csv');pr=load('predictions.csv')
    ex=co[(co.split=='test')&(co.sequence=='01')&(co.frame==0)]
    p('Örnek 01/t000: '+', '.join(f'{r.method} tahmin={r.pred_count}, TRA={r.true_count}' for r in ex.itertuples())+'. D12 kararları: '+', '.join(f'{r.method}={int(r.prediction)}' for r in pr[(pr.split=='test')&(pr.sequence=='01')&(pr.frame==0)&(pr.experiment=='D12')].itertuples())+'.')
    for method in ['A','B']:
        vals={ex:float(mr(method,ex).balanced_accuracy) for ex in ['D01','D02','D03']};best=max(vals,key=vals.get)
        p(f'{method} tek özellik gruplarında en yüksek test BA {best} ({vals[best]:.3f}); tek eşik D11={fmt(mr(method,"D11").balanced_accuracy)}, 3 özellik D10={fmt(mr(method,"D10").balanced_accuracy)}, 24 özellik D07={fmt(mr(method,"D07").balanced_accuracy)}. Test sonuçları parametre seçmek için kullanılmamıştır.')
    q=load('visual_control.csv')
    for method in ['A','B']:
        human_error=q.human_prediction!=q.label;alg_error=q[method+'_D12']!=q.label
        p(f'Görsel ve {method}-D12 ortak hata {int((human_error&alg_error).sum())}/10; yalnız insan {int((human_error&~alg_error).sum())}, yalnız algoritma {int((~human_error&alg_error).sum())}.')
    p('Parlaklık, arka plan, kuantalama, zaman içinde iz tekrarı ve görüntüleme koşulları sekans bilgisini taşıyabilir. D15 sonrasında gürültü yapısı, göreli doku ve maske sınırları korunabilir. İki kayıtta öğrenilen kararın yeni kayıtlara taşınabilirliği kanıtlanmamıştır. Gelecekte farklı kayıtlar, bağımsız deney günleri ve çok sayıda tam uzman maskesi ile kayıt düzeyinde ayrılmış test tasarımı gerekir.')
    if discussion_notes:sub('Öğrencinin ek gözlemleri');p(discussion_notes)
    page()
    head('17. İsteğe bağlı deneyler ve kaynaklar')
    p('B1 uygulanmadı: testte kapsamı doğrulanmış tam GT kareleri yok. Bölünme değiştirilmedi ve ST uzman GT yerine kullanılmadı. B2, B3, B4 ayrı bonus deneyleridir; ana 32 deneyle karıştırılmaz.')
    for filename,cols,cap in [('bonus_B2_summary.csv',['method','subset','n0','n1','balanced_accuracy','f1'],'B2 ortak GT nesneleri'),('bonus_B3_metrics.csv',['method','split','n0','n1','balanced_accuracy','f1'],'B3 arka plan ve çekirdek ortalaması'),('bonus_B4_summary.csv',['method','subset','n0','n1','balanced_accuracy','f1'],'B4 tekrarlayan izler')]:
        if (OUT/filename).exists():
            try:q=load(filename);table(q[cols].values.tolist(),cols,cap)
            except pd.errors.EmptyDataError:p(cap+': geçerli örnek yok.')
    if (OUT/'bonus_B2_common.csv').exists():
        try:
            q=load('bonus_B2_common.csv');p(f'B2 ortak nesneler: ikisi doğru {int((q.correct_A&q.correct_B).sum())}, yalnız A {int((q.correct_A&~q.correct_B).sum())}, yalnız B {int((~q.correct_A&q.correct_B).sum())}, ikisi yanlış {int((~q.correct_A&~q.correct_B).sum())}.')
        except Exception:pass
    p('Kaynaklar: Cell Tracking Challenge, Fluo-N2DH-GOWT1 eğitim arşivi: https://celltrackingchallenge.net/2d-datasets/ ; öğretim elemanı final yönergesi (2026–2027 v5) ve UNet_Starter_v2; vize kodu: https://github.com/Melisa577/Goruntu_Isleme ; Ronneberger, Fischer & Brox (2015), U-Net: Convolutional Networks for Biomedical Image Segmentation, arXiv:1505.04597. Kullanılan açık kaynak kütüphane sürümleri config.json içinde kayıtlıdır.')
    def footer(canvas,doc):
        canvas.setStrokeColor(colorset['pale']);canvas.line(42,38,553,38);canvas.setFont('DejaVu',8);canvas.setFillColor(colorset['muted']);canvas.drawString(42,25,'Görüntü İşleme | Melisa Lotfi Azar');canvas.drawRightString(553,25,str(doc.page))
    file=OUT/'Rapor.pdf'
    doc=SimpleDocTemplate(str(file),pagesize=A4,rightMargin=42,leftMargin=42,topMargin=39,bottomMargin=47,title='Görüntü İşleme Final Projesi',author='Melisa Lotfi Azar')
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    # private delivery includes imagery and weights, never upload this archive to GitHub.
    with zipfile.ZipFile('03_private_submission.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p0 in OUT.rglob('*'):
            if p0.is_file() and 'objects' not in p0.parts:z.write(p0,str(p0.relative_to(OUT)))
        for n in ['main.ipynb','UNet_Starter.ipynb','README.md','requirements.txt','analysis_pipeline.py','unet_train.py','report_generator.py']:
            if Path(n).exists():z.write(n,n)
    print(file,'ve 03_private_submission.zip oluşturuldu.')
    return file
