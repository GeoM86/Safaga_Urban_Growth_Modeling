<div dir="rtl">

# إعادة إنتاج النتائج

## 1. المتطلبات

- بيئة Python بالمكتبات المذكورة في [بيئة العمل](02_environment.md).
- حساب Google Earth Engine ومشروع مفعّل (للخطوات التي تستدعي المرئيات أو تصنف في Earth Engine).
- نحو 1 جيجابايت مساحة حرة للبيانات المولدة.
- الملف المحلي ‎`local/restricted_area.json`‎ لقناع المنطقة ذات الاستخدام الخاص (يُطلب من الباحث)، وصيغته: ‎`{"boxes_utm36n": [[xmin, xmax, ymin, ymax], ...]}`‎ بإحداثيات EPSG:32636. تحتاجه الخطوات 16 و22–35 و38 لحساب الأرقام المدنية، ولا يُرفع إلى المستودع لأن القناع داخلي لا يُعرض.

## 2. قواعد عامة

- كل السكربتات تُشغَّل من جذر المستودع: ‎`python scripts/NN_name.py`‎.
- لا يكتب أي سكربت فوق مخرج موجود مختلف عنه؛ لإعادة إنتاج مخرج عمداً يُضاف ‎`--overwrite`‎. والاستثناء الخطوة 36 (تعيد نسخ المنتجات النهائية وبناء ‎`Final_Summary.xlsx`‎ من مصادرها في كل تشغيل) والخيار ‎`--score`‎ في الخطوة 37.
- البذرة العشوائية 42 ثابتة، فتعطي إعادة التشغيل النتائج نفسها.
- تسميات المراجعة العمياء مدخلات من الباحث موجودة في ‎`2003/labelling/`‎ و‎`2014/labelling/`‎ و‎`2025/labelling/`‎؛ والسكربتات التي تولد صفحات المراجعة (10، 12، 21، 29e، 37) تنشئ ملفات تسمية فارغة إذا لم تجدها، وتتوقف إذا وجدت ملفات مملوءة دون أن تكتب فوقها. **تنبيه:** الخيار ‎`--overwrite`‎ مع هذه السكربتات يستبدل ملفات التسمية المملوءة بملفات فارغة، فلا يُستخدم إلا بعد نسخها احتياطياً.

## 3. المسار الكامل بالترتيب

| الترتيب | الأمر | يحتاج Earth Engine |
|---|---|---|
| 1 | ‎`python scripts/01_setup_grid.py`‎ | نعم |
| 2 | ‎`python scripts/02_landsat2003_inventory.py`‎ | نعم |
| 3 | ‎`python scripts/03_composite2003_features.py`‎ | نعم |
| 4 | ‎`python scripts/04_urban_seeds_2003.py`‎ | نعم |
| 5 | ‎`python scripts/05_samples_2003.py`‎ | نعم |
| 6 | ‎`python scripts/06_spatialcv_2003.py`‎ | نعم |
| 7 | ‎`python scripts/07_provisional_map_2003.py`‎ | نعم |
| 8 | ‎`python scripts/08_gravel_plain_samples_2003.py`‎ | نعم |
| 9 | ‎`python scripts/09_experiments_2003.py`‎ | نعم |
| 10 | ‎`python scripts/10_grey_plain_chips_2003.py`‎ ثم ‎`10b_grey_plain_intrarater_2003.py`‎ | لا |
| 11 | ‎`python scripts/11_grey_plain_samples_2003.py`‎ | نعم |
| 12 | ‎`python scripts/12_east_strip_review_2003.py`‎ | نعم |
| 13 | ‎`python scripts/13_apply_review_2003.py`‎ | نعم |
| 14 | ‎`python scripts/14_final_2003.py`‎ | نعم |
| 15 | ‎`python scripts/15_oversampling_2003.py`‎ | نعم |
| 16 | ‎`python scripts/16_freeze_2003.py`‎ | نعم |
| 17–23 | ‎`17_landsat2014_inventory.py`‎ … ‎`23_freeze_2014.py`‎ | نعم (عدا 21) |
| 24 | ‎`python scripts/24_roads_growth_2003_2014.py`‎ | لا |
| 25 | ‎`python scripts/25_drivers_2003.py`‎ | نعم |
| 26–27b | ‎`26_rf_growth_2003_2014.py`‎، ‎`27_ca_calibration_2003_2014.py`‎، ‎`27b_regional_demand_2003_2014.py`‎ | لا |
| 28 | ‎`python scripts/28_predicted_2025.py`‎ | نعم |
| 29a–31 | ‎`29a`‎ … ‎`29e`‎، ثم ‎`30_model_2025.py`‎، ‎`31_freeze_2025.py`‎ | نعم (عدا 29e و31) |
| 32 | ‎`python scripts/32_validation_2025.py`‎ | لا |
| 33–35 | ‎`33_recalibration_2014_2025.py`‎، ‎`34_predicted_2035.py`‎، ‎`35_scenarios_2035.py`‎ | 34 و35 |
| 36 | ‎`python scripts/36_final_products.py`‎ | لا |
| 37 | ‎`python scripts/37_intrarater_2003.py --score`‎ | لا |
| 38 | ‎`python scripts/38_terrain_rule_revision.py --check`‎ | لا |
| الأشكال | ‎`python thesis_figures/make_figures.py`‎ | لا |
| طبقات ArcGIS | ‎`python thesis_figures/build_arcgis_layers.py`‎ | لا |

## 4. مسار مختصر دون Earth Engine

لإعادة إنتاج أرقام الفصل v3 وأشكاله وطبقات ArcGIS Pro فقط (الخطوة 38 وما بعدها) يكفي الحصول من الباحث على الملفات الآتية ووضعها في مساراتها داخل المستودع، دون أي استدعاء لـ Google Earth Engine:

| الملف | الاستخدام |
|---|---|
| ‎`Final_Products/Safaga_Urban_2003_Final.tif`‎، ‎`_2014_Final.tif`‎، ‎`_2025_Observed.tif`‎ | الخرائط المجمدة (المدخل الأساسي، ومرجع الإسناد الجغرافي) |
| ‎`Drivers/drv2003_slope.tif`‎، ‎`drv2003_dist_coast.tif`‎، ‎`drv2003_dist_port.tif`‎ | المحركات الثابتة وقناع التضاريس |
| ‎`Model/Safaga_Constraints_Planned_2035.tif`‎ | قيود سيناريو النمو المخطط |
| ‎`local/restricted_area.json`‎ | قناع المنطقة ذات الاستخدام الخاص (داخلي، غير مرفوع) |
| ‎`2003/Safaga_feat2003.tif`‎، ‎`2014/Safaga_feat2014.tif`‎، ‎`2025/Safaga_feat2025.tif`‎ | مكدسات المتغيرات (قواعد المياه وخلفيات الخرائط) |
| ‎`Final_Products/Safaga_Urban_2025_Predicted.tif`‎، ‎`Safaga_Urban_2035_Predicted.tif`‎، ‎`_Compact.tif`‎، ‎`_Planned.tif`‎، و‎`Model/Safaga_Growth_2003_2014.tif`‎، ‎`Safaga_Growth_2014_2025.tif`‎، ‎`Safaga_Predicted_2025_PRFonly.tif`‎ | للفحص ‎`--check`‎ فقط (مقارنة السلسلة بالمخرجات الأصلية) |

أما ‎`Model/grid_config.json`‎ وجداول العتبات (‎`Tables/04_seed_thresholds.csv`‎ و‎`19_seed_thresholds_2014.csv`‎ و‎`29c_seed_thresholds_2025.csv`‎) فموجودة في المستودع. ثم:

<div dir="ltr">

```bash
python scripts/38_terrain_rule_revision.py --check
python thesis_figures/make_figures.py
python thesis_figures/build_arcgis_layers.py
```

</div>

## 5. التحقق من صحة إعادة الإنتاج

1. **بصمات الخرائط النهائية:** قارن بصمة SHA-256 لكل ملف في ‎`Final_Products/`‎ بما في ‎`Final_Products/checksums.csv`‎.
2. **سلسلة النمذجة:** يعيد ‎`38_terrain_rule_revision.py --check`‎ تشغيل الخطوات 24–35 بقناع فارغ ويقارن الناتج بالمخرجات المجمدة (النمو في الفترتين، والتنبؤين بعام 2025، وسيناريوهات 2035 الثلاثة)؛ ويجب أن تكون كل النتائج ‎`PASS (0 px differ)`‎، ثم يطبق قاعدة التضاريس.
3. **الأرقام:** تُقارن الأرقام الناتجة بـ ‎`Revision_TerrainRule/38_terrain_rule_summary.csv`‎ و‎`38_terrain_rule_numbers.json`‎.
4. **الأشكال:** يعيد ‎`make_figures.py`‎ إنتاج صور الفصل v3 بالأبعاد نفسها، وقد طابقتها بكسلاً ببكسل عند الاختبار.

## 6. الزمن التقريبي

- الخطوات التي تعمل في Earth Engine: دقائق لكل خطوة، بحسب ضغط الخادم.
- الخطوة 38 مع ‎`--check`‎: تشغيل السلسلة مرتين (بقناع فارغ ثم بالقاعدة)، يتضمن كل منهما تدريب نموذجي الغابات العشوائية (700 شجرة) مع التحقق المتقاطع وأهمية التبديل، و132 محاكاة لشبكتي معايرة الخلايا الذاتية، ثم محاكاة التنبؤ والسيناريوهات؛ ويتوقف الزمن على عدد أنوية المعالج لأن التدريب يستخدمها كلها.

## 7. الإصدارات المسجلة في Git

كل خطوة معتمدة أُودعت في مستودع Git المحلي للمشروع بتاريخها، وكذلك القواعد المسجلة مسبقاً قبل تشغيلها (مثل تجميد تنبؤ 2025 وقواعد التحقق). أما هذا المستودع فنسخة نظيفة منه أُعدت للنشر، دون سجل الإصدارات القديم ودون البيانات الكبيرة.

## 8. التشغيل في Google Colab

1. ارفع مجلد المشروع إلى Google Drive، وافتح ‎`Safaga_Chapter5_Colab.ipynb`‎ في Colab.
2. عدّل في الخلية الأولى مسار المشروع على Drive ومعرّف مشروع Earth Engine، ثم شغّل الخلايا بالترتيب.
3. **الجزء أ:** الخطوات 01–31 (إعادة التصنيف)، ثم مقارنة الخرائط ببصمات ‎`Final_Products/checksums.csv`‎ (PASS أو DIFF لكل خريطة).
4. **الجزء ب:** الخطوات 32–36 ثم ‎`38 --check`‎.
5. **الجزء ج:** الخطوات 63a و63 و64 و65 و66، ثم جدول النتائج والأشكال، وملف مضغوط بالمخرجات.
6. يلزم الملف المحلي ‎`local/restricted_area.json`‎ كما في الخطوات المحلية.

</div>
