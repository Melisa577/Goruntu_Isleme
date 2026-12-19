# Görüntü İşleme Final Projesi • 2026–2027

**Melisa Lotfi Azar** · Fluo-N2DH-GOWT1 · seed = 12902 + 2026 = 14928

Vize: https://github.com/Melisa577/Goruntu_Isleme
Öğretim elemanı yönergesi: Görüntü İşleme Final Ödevi 2026–2027 v5 (19 sayfa).

## Durum (teslimden önce okuyunuz)
- A ve B yöntemi için 32 ana deneyin doğrulama ve test sonuçları kaydedilmiştir; ilk commit içindeki kilitli tahminler değişmemiştir.
- U-Net eğitimi Tesla T4 ile tamamlandı (seed=14928, PILOT=False). Test metrikleri ilk kilit commit’inden sonra hesaplanmıştır.
- Bu commit test metriklerini ve sonuç CSV’lerini içerir. Rapor, gerçek commit kimlikleriyle Colab’da oluşturulur ve ağırlıklar/görseller özel teslim arşivinde saklanır.
- Test tahminleri, test metriklerinden **önce** dondurulur. Teste bakarak parametre değiştirmeyin.
- Nihai rapor, çalıştırma sonrasında gerçek CSV kayıtlarından oluşturulur; çıkan raporu ve grafiklerini okuyup kendi gözlemlerinizi ekleyiniz. Rapor algoritmik taslaktır, öğrenci tarafından kontrol edilmelidir.

## Colab'da tek defterle çalıştırma
1. main.ipynb dosyasını https://colab.research.google.com/ üzerinden yükleyin.
2. Çalışma zamanı > Çalışma zamanı türünü değiştir > GPU (mümkünse T4). Öğretim elemanı U-Net eğitimini öğrencinin çalıştırmasını ister.
3. İlk hücreler gerekli yardımcı dosyaları oluşturur. Resmî veri arşivi otomatik indirilir; indirme başarısızsa aşağıdaki ZIP'i data.zip adıyla Colab'a yükleyin.
4. Kör görsel tahmin hücresinde iki etiketli örneğe bakın ve 10 görsel için sırayla 0 (01) veya 1 (02) yazın. Dosya adlarını/etiketleri incelemeyin. Sayısal sonuçları görmeden bu tahminleri kaydedin.
5. Eğitim hücresi PILOT=False ile 98 geliştirme ve 32 doğrulama karesinde U-Net'i sıfırdan eğitir. Eğitim uzun sürebilir. GPU belleği yetersizse BS=4 gibi daha küçük batch gerekçesini rapora ekleyip **baştan** çalıştırın; model mimarisini değiştirmeyin.
6. Analiz ve kilitleme hücresi 32 deneyin tahminlerini ve yapılandırmayı yazar. 01_prediction_lock.zip dosyasını indirin; açıp CSV/JSON dosyaları ile bu paketin kaynak kodlarını (temiz notebook) erişilebilir GitHub deponuza, örneğin final/ altında yükleyin. İlk commit hash'i kopyalayın.
7. Sonraki hücrede gerçek ilk commit hash'ini ve proje bağlantısını girin. Test değerlendirmesi ve kontroller çalışır. 02_evaluation_public.zip dosyasını açıp yeni sonuç dosyalarını aynı GitHub konumuna ikinci commit olarak yükleyin; bu commit hash'ini kopyalayın.
8. Rapor hücresinde tam öğrenci numarası, ikinci commit hash'i ve kendi görsel/hata gözlemlerinizi girin. 03_private_submission.zip ve private/results/Rapor.pdf oluşur. PDF'yi ve tabloları kontrol edin. Özel teslim arşivinde ağırlıklar ve mikroskop görselleri bulunur; bunu GitHub'a yüklemeyin.
9. Yönergedeki teslim platformuna gerçek nihai raporu, özel ZIP'i (veya öğretim üyesinin istediği dosyaları) ve erişilebilir GitHub bağlantısını verin.

UNet_Starter.ipynb öğretim elemanının ayrı defterinin uyarlanmış halidir; mimari/eğitim değişmemiş, seed ve çıkarım süresi eklenmiştir. main.ipynb aynı kodun içeriğini çalıştırır. İki kez eğitmek gerekmez. Ayrı defter kullanıldıysa nihai UNet_final_14928.zip arşivini final/14928/ içine çıkararak ana defterin eğitim bölümünden devam edilebilir.
Her iki defterde GitHub'a yüklemeden önce Edit > Clear all outputs (tüm çıktıları temizle) yapın.

## Veri ve protokol
- Resmî veri: https://data.celltrackingchallenge.net/training-datasets/Fluo-N2DH-GOWT1.zip
- Veri sayfası: https://celltrackingchallenge.net/2d-datasets/
- 01 = sınıf 0, 02 = sınıf 1; 000–016 test, 022–037 doğrulama, 043–091 geliştirme; 017–021 ve 038–042 tampon.
- Her yöntemde aynı 164 kare; 184 kare envanteri; ST eğitim, TRA sayım ve iz, GT yalnız kapsamı doğrulanmış değerlendirme.
- Testte 01 için 11, 02 için 1 GT/SEG dosyası görüldü; hepsi kısmi (TRA ile kontrol). Tam kare test GT Dice/IoU NA; ST ayrı gösterilir.
- A: ham görüntüde >25, eliptik 3×3 opening, closing, alan >=50 px, 8 komşuluk. Vize yöntemi değiştirilmedi. B: öğretim elemanı U-Net, ST ile tek model, sigmoid ≥0,50, aynı maske temizliği.
- Sınır nesneleri iki yöntemde tutulur ve işaretlenir. Watershed kullanılmadı; birleşme/parçalanma incelenir.
- 24 ölçü ve D15 için lokal GLCM; D07 ön işleme aynı maskelerle; ortak geliştirme medianı/z puanı/Fisher/Spearman; D01–D16 A ve B.
- Test sonuçları hesaplanmadan önce hash manifesti ve tahminler kaydedilir. İlk commit kimliğini kullanıcı girmek zorundadır; kod hash biçimini kontrol eder, uzak GitHub'da commit varlığını otomatik doğrulamaz.

## Sonuç dosyaları
| Dosya | İçerik |
|---|---|
| split.csv | 184 kare, boyut, yoğunluk, referans varlığı, vize örtüşmesi |
| config.json | bütün ayarlar, seed, eğitim ve sınıf merkezleri |
| training.csv | epoch kayıtları |
| segmentation.csv / segmentation_summary.csv | piksel ve TRA sayım sonuçları, referans ve n |
| pixel_metrics.csv / count_metrics.csv / annotation_scope.csv | ayrıntı, GT kapsamı |
| cells.csv / frames.csv | 24 ve 72 temel öznitelik (artı kimlikler, kontrol/D15 sütunları) |
| selection.csv | istatistikler ve seçilen sütunlar |
| predictions.csv / metrics.csv | A/B × 16 deney × 2 grup |
| glcm_directions.csv / glcm_summary.csv | dört GLCM ayarı |
| visual_control.csv / preprocessing_control.csv / boundary_errors.csv | zorunlu kontroller |
| gt_matches.csv / error_counts.csv / track_overlap.csv | eşleşmeler, hata ve iz analizleri |
| bonus_B2*, bonus_B3*, bonus_B4* | isteğe bağlı deneyler; B1 tam GT yetersizliği nedeniyle yapılmaz |
| figures/ | grafik ve örnekler (özel teslim) |
| Rapor.pdf / best_model.pth | gerçek çalıştırma sonrası oluşur, özel teslim |

## Kaynaklar
Öğretim elemanının U-Net başlangıç kodu ve final yönergesi; Cell Tracking Challenge; Ronneberger, Fischer & Brox (2015), U-Net (arXiv:1505.04597); vize GitHub kodu. Kullanılan sürümler config.json içinde kaydedilir.

## Yerel test
python -m unittest test_pipeline.py (yapay küçük diziler üzerinde işlev testleri; gerçek deney sonucu değildir).
