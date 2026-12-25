# from pathlib import Path
# import io, html, joblib
# import numpy as np
# import pandas as pd
# import streamlit as st
# import plotly.express as px

# st.set_page_config(page_title="DUX-Aware Intelligence Platform", page_icon="🧠", layout="wide")

# APP_DIR = Path(__file__).resolve().parent
# PROJECT_DIR = APP_DIR.parent
# MODEL_PATHS = {
#     "any_positive": PROJECT_DIR / "08_Advanced_XGBoost_Research/any_positive/FINAL_XGBOOST_MODEL.joblib",
#     "moderate_or_higher_33": PROJECT_DIR / "08_Advanced_XGBoost_Research/moderate_or_higher_33/FINAL_XGBOOST_MODEL.joblib",
# }
# DATASET_PATHS = {
#     "any_positive": PROJECT_DIR / "07_Advanced_Research_Results/tables/repaired_with_jerk/any_positive_window_dataset_with_jerk.csv",
#     "moderate_or_higher_33": PROJECT_DIR / "07_Advanced_Research_Results/tables/repaired_with_jerk/moderate_or_higher_33_window_dataset_with_jerk.csv",
# }

# LANGS = {"English": "en", "العربية": "ar", "中文": "zh"}
# TEXT = {
# "en": {
# "language":"Language","workspace":"WORKSPACE","overview":"Overview","detection":"Detection Studio","explorer":"Dataset Explorer","models":"Model Intelligence","explain":"Explainable AI","live":"Live Interaction",
# "tag":"HUMAN INTERACTION INTELLIGENCE","hero":"Understand interaction.\nSupport better learning.","desc":"A research platform for analysing interaction behaviour and identifying signals associated with operational confusion labels in the DUX dataset.",
# "connected":"MODEL CONNECTED","unavailable":"MODEL UNAVAILABLE","model":"Detection model","any":"Any positive label","moderate":"Moderate or higher (33)",
# "features":"Model features","threshold":"Decision threshold","window":"Window duration","active":"Active model","research":"RESEARCH WORKSPACE","research_desc":"A unified environment for behavioural signals, machine learning and explainability.",
# "note":"Research note: outputs represent signals associated with the dataset's operational confusion labels. They are not psychological or clinical diagnoses.",
# "input":"DATA INPUT","source":"Data source","project":"Use matching project dataset","upload":"Upload processed DUX dataset","run":"RUN DETECTION","running":"Running model inference…",
# "rows":"Windows","signals":"Predicted signals","none":"No signal","mean":"Mean probability","distribution":"Prediction distribution","prob_dist":"Probability distribution","records":"Prediction records","download":"Download prediction results",
# "missing":"Missing required model features","all":"All required model features are available.","dataset_profile":"DATASET PROFILE","columns":"Columns","missing_values":"Missing values","numeric":"Numeric features","preview":"Dataset preview","choose":"Choose a feature","model_spec":"MODEL SPECIFICATION","algorithm":"Algorithm","target":"Target definition","target_column":"Bundle target column","model_file":"Model file","exists":"Model file exists","not_exists":"Model file not found","schema":"FEATURE SCHEMA","schema_desc":"Exact feature names and order stored in the trained model bundle.",
# "shap_desc":"Review SHAP analysis artefacts produced by the research pipeline.","shap_missing":"A readable SHAP importance table was not found. Existing plots can be reviewed in the research results folder.",
# "live_desc":"A consent-first architecture for future real-time behavioural analysis.","planned":"Live collection is not active. No interaction data is being collected.",
# "privacy":"PRIVACY BY DESIGN","privacy_desc":"The future collector must never capture typed text, actual key values, passwords or form contents. Explicit consent and a visible stop control are required.",
# "footer":"RESEARCH PROTOTYPE · NOT A CLINICAL DIAGNOSTIC SYSTEM","not_loaded":"Not loaded","project_missing":"The matching project dataset was not found at the expected path.",
# "load_error":"Model loading error","data_error":"Could not process the selected dataset","no_model":"The selected model is unavailable.","ready":"READY","planned_label":"PLANNED",
# "consent":"Explicit user consent","events":"Permitted event timing and movement metadata","windows":"Five-second feature windows","engineering":"Validated 77-feature transformation","inference":"Trained model inference","support":"Optional adaptive learning support",
# "positive":"Confusion signal","negative":"No confusion signal","integrity":"Input validation","integrity_ok":"Feature names and order match the selected model bundle.","download_schema":"Download feature schema",
# },
# "ar": {
# "language":"اللغة","workspace":"مساحة العمل","overview":"نظرة عامة","detection":"استوديو الكشف","explorer":"مستكشف البيانات","models":"ذكاء النماذج","explain":"الذكاء الاصطناعي القابل للتفسير","live":"التفاعل المباشر",
# "tag":"ذكاء تحليل التفاعل البشري","hero":"افهم التفاعل.\nوادعم تعلّمًا أفضل.","desc":"منصة بحثية لتحليل سلوك التفاعل وتحديد الإشارات المرتبطة بوسوم الارتباك التشغيلية في مجموعة بيانات DUX.",
# "connected":"النموذج متصل","unavailable":"النموذج غير متاح","model":"نموذج الكشف","any":"أي وسم إيجابي","moderate":"متوسط أو أعلى (33)",
# "features":"ميزات النموذج","threshold":"عتبة القرار","window":"مدة النافذة","active":"النموذج النشط","research":"مساحة البحث","research_desc":"بيئة موحدة لتحليل الإشارات السلوكية والتعلم الآلي وقابلية التفسير.",
# "note":"ملاحظة بحثية: تمثل المخرجات إشارات مرتبطة بوسوم الارتباك التشغيلية في مجموعة البيانات، ولا تمثل تشخيصًا نفسيًا أو طبيًا.",
# "input":"إدخال البيانات","source":"مصدر البيانات","project":"استخدم بيانات المشروع المطابقة","upload":"ارفع مجموعة بيانات DUX المعالجة","run":"تشغيل الكشف","running":"جارٍ تنفيذ استدلال النموذج…",
# "rows":"النوافذ","signals":"الإشارات المتوقعة","none":"لا توجد إشارة","mean":"متوسط الاحتمال","distribution":"توزيع التنبؤات","prob_dist":"توزيع الاحتمالات","records":"سجلات التنبؤ","download":"تنزيل نتائج التنبؤ",
# "missing":"ميزات النموذج المطلوبة غير موجودة","all":"جميع ميزات النموذج المطلوبة متوفرة.","dataset_profile":"ملف مجموعة البيانات","columns":"الأعمدة","missing_values":"القيم المفقودة","numeric":"الميزات الرقمية","preview":"معاينة البيانات","choose":"اختر ميزة","model_spec":"مواصفات النموذج","algorithm":"الخوارزمية","target":"تعريف الهدف","target_column":"عمود الهدف في الحزمة","model_file":"ملف النموذج","exists":"ملف النموذج موجود","not_exists":"ملف النموذج غير موجود","schema":"مخطط الميزات","schema_desc":"أسماء الميزات وترتيبها كما حُفظت في حزمة النموذج المدرب.",
# "shap_desc":"مراجعة مخرجات تحليل SHAP التي أنتجها مسار البحث.","shap_missing":"لم يتم العثور على جدول أهمية SHAP قابل للقراءة. يمكن مراجعة الرسوم الموجودة في مجلد نتائج البحث.",
# "live_desc":"بنية مستقبلية لتحليل السلوك في الوقت الفعلي، تبدأ بموافقة المستخدم.","planned":"جمع البيانات المباشر غير نشط. لا يتم جمع أي تفاعلات حاليًا.",
# "privacy":"الخصوصية منذ التصميم","privacy_desc":"يجب ألا يجمع النظام النص المكتوب أو قيم المفاتيح الفعلية أو كلمات المرور أو محتوى النماذج. يجب الحصول على موافقة صريحة وتوفير زر إيقاف واضح.",
# "footer":"نموذج بحثي أولي · ليس نظامًا للتشخيص الطبي","not_loaded":"لم يتم التحميل","project_missing":"لم يتم العثور على مجموعة البيانات المطابقة في المسار المتوقع.",
# "load_error":"خطأ في تحميل النموذج","data_error":"تعذرت معالجة مجموعة البيانات المختارة","no_model":"النموذج المختار غير متاح.","ready":"جاهز","planned_label":"مخطط له",
# "consent":"موافقة صريحة من المستخدم","events":"توقيت الأحداث وبيانات الحركة المسموح بها","windows":"نوافذ ميزات مدتها خمس ثوانٍ","engineering":"تحويل موثّق إلى 77 ميزة","inference":"استدلال النموذج المدرب","support":"دعم تعليمي تكيفي اختياري",
# "positive":"إشارة مرتبطة بالارتباك","negative":"لا توجد إشارة","integrity":"التحقق من المدخلات","integrity_ok":"أسماء الميزات وترتيبها متوافقان مع حزمة النموذج المختار.","download_schema":"تنزيل مخطط الميزات",
# },
# "zh": {
# "language":"语言","workspace":"工作区","overview":"总览","detection":"检测工作台","explorer":"数据集浏览器","models":"模型分析","explain":"可解释人工智能","live":"实时交互",
# "tag":"人机交互智能分析","hero":"理解交互。\n助力更好的学习。","desc":"一个研究平台，用于分析交互行为，并识别与 DUX 数据集中操作性困惑标签相关的信号。",
# "connected":"模型已连接","unavailable":"模型不可用","model":"检测模型","any":"任意正向标签","moderate":"中等或更高（33）",
# "features":"模型特征数","threshold":"决策阈值","window":"窗口时长","active":"当前模型","research":"研究工作区","research_desc":"集行为信号、机器学习与可解释性于一体的研究环境。",
# "note":"研究说明：输出表示与数据集操作性困惑标签相关的信号，不构成心理或临床诊断。",
# "input":"数据输入","source":"数据来源","project":"使用项目中匹配的数据集","upload":"上传经过处理的 DUX 数据集","run":"运行检测","running":"正在运行模型推理…",
# "rows":"窗口数","signals":"预测信号","none":"无信号","mean":"平均概率","distribution":"预测分布","prob_dist":"概率分布","records":"预测记录","download":"下载预测结果",
# "missing":"缺少模型所需特征","all":"模型所需特征均已提供。","dataset_profile":"数据集概况","columns":"列数","missing_values":"缺失值","numeric":"数值特征","preview":"数据预览","choose":"选择特征","model_spec":"模型规格","algorithm":"算法","target":"目标定义","target_column":"模型包中的目标列","model_file":"模型文件","exists":"模型文件存在","not_exists":"未找到模型文件","schema":"特征结构","schema_desc":"从已训练模型包中读取的准确特征名称及顺序。",
# "shap_desc":"查看研究流程生成的 SHAP 分析结果。","shap_missing":"未找到可读取的 SHAP 重要性表。仍可在研究结果文件夹中查看已有图表。",
# "live_desc":"面向未来实时行为分析的用户授权优先架构。","planned":"实时采集尚未启用，目前不会收集任何交互数据。",
# "privacy":"隐私保护设计","privacy_desc":"采集器不得记录输入文本、实际按键值、密码或表单内容。必须获得明确同意，并提供清晰的停止控制。",
# "footer":"研究原型 · 非临床诊断系统","not_loaded":"尚未加载","project_missing":"未在预期路径中找到匹配的数据集。",
# "load_error":"模型加载错误","data_error":"无法处理所选数据集","no_model":"所选模型不可用。","ready":"就绪","planned_label":"计划中",
# "consent":"用户明确授权","events":"允许采集的事件时间与移动元数据","windows":"五秒特征窗口","engineering":"经过验证的 77 维特征转换","inference":"已训练模型推理","support":"可选的自适应学习支持",
# "positive":"困惑相关信号","negative":"无困惑信号","integrity":"输入验证","integrity_ok":"特征名称和顺序与所选模型包一致。","download_schema":"下载特征结构",
# }}

# def tr(k): return TEXT[st.session_state.get("lang","en")][k]
# def rtl(): return st.session_state.get("lang","en") == "ar"

# def theme():
#     direction = "rtl" if rtl() else "ltr"
#     align = "right" if rtl() else "left"
#     font = "Noto Sans Arabic" if rtl() else ("Noto Sans SC" if st.session_state.lang=="zh" else "DM Sans")
#     st.markdown(f"""
#     <style>
#     @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Noto+Sans+Arabic:wght@400;500;600;700;800&family=Noto+Sans+SC:wght@400;500;600;700;800&display=swap');
#     :root{{--bg:#07111F;--panel:#0D1B2D;--line:#203650;--text:#EAF2FC;--teal:#4DE0D0;}}
#     html,body,[class*="css"]{{font-family:'{font}',sans-serif;}}
#     .stApp{{background:radial-gradient(ellipse at 85% -8%,rgba(46,117,143,.22),transparent 32%),linear-gradient(145deg,#07111F,#091727 60%,#081321);color:var(--text);}}
#     .stApp{{direction:{ "rtl" if rtl() else "ltr" };}}
#     .block-container{{direction:{ "rtl" if rtl() else "ltr" };}}
#     .stMarkdown, .stText, .stCaption, [data-testid="stMetricLabel"]{{text-align:{align};}}
#     .block-container{{max-width:1580px;padding-top:1.5rem;padding-bottom:2.5rem;}}
#     section[data-testid="stSidebar"]{{background:linear-gradient(180deg,#0A1728,#091321);border-right:1px solid var(--line);}}
#     section[data-testid="stSidebar"] *{{text-align:{align};}}
#     h1,h2,h3,h4{{color:#EAF2FC!important;letter-spacing:-.4px;}}
#     p,label{{color:#B3C3D5;}}
#     div[data-testid="stMetric"]{{background:linear-gradient(145deg,#11243A,#0D1B2D);border:1px solid #233B56;border-radius:16px;padding:17px;}}
#     div[data-testid="stMetricValue"]{{color:#F2F7FF;font-weight:800;}}
#     .stButton>button{{border:1px solid #3A9D9A;border-radius:11px;background:linear-gradient(100deg,#31C9BD,#4A9FD8);color:#061522;font-weight:800;min-height:2.7rem;}}
#     .stButton>button:hover{{background:linear-gradient(100deg,#55E5D8,#80B6FF);color:#061522;}}
#     div[data-baseweb="select"]>div{{background:#12243A;border-color:#29415E;border-radius:10px;}}
#     div[data-testid="stFileUploader"]{{background:#0D1B2D;border:1px dashed #35516F;border-radius:14px;padding:12px;}}
#     div[data-testid="stDataFrame"]{{border:1px solid #203650;border-radius:12px;}}
#     hr{{border-color:#203650;}}
#     .brand{{font-size:25px;font-weight:800;letter-spacing:-1px;color:#F4F8FF;}}
#     .brand-sub{{font-size:9px;letter-spacing:2px;color:#4DE0D0;font-weight:800;}}
#     .eyebrow,.kicker{{font-size:10px;letter-spacing:1.9px;color:#4DE0D0;font-weight:800;margin-bottom:10px;}}
#     .hero{{background:linear-gradient(112deg,#133046,#12233A 58%,#23274B);border:1px solid #2B4B67;border-radius:23px;padding:31px 34px;margin:5px 0 23px;box-shadow:0 18px 55px #0003;}}
#     .hero-title{{font-size:clamp(28px,3vw,42px);font-weight:800;line-height:1.25;white-space:pre-line;color:#F4F8FF;}}
#     .hero-desc{{font-size:14px;line-height:1.9;color:#B8C9DB;max-width:850px;margin-top:12px;}}
#     .tile{{background:linear-gradient(145deg,#12243A,#0D1B2D);border:1px solid #263F5B;border-radius:15px;padding:17px 19px;margin-bottom:10px;}}
#     .tile-num{{font-size:10px;color:#4DE0D0;font-weight:800;letter-spacing:1px;}}
#     .tile-title{{font-size:15px;color:#EFF6FF;font-weight:700;margin:5px 0;}}
#     .tile-desc{{font-size:11px;color:#93A9C1;line-height:1.7;}}
#     .status{{display:inline-block;border:1px solid #267864;background:#10372F;color:#6AE6B9;border-radius:25px;padding:6px 10px;font-size:10px;font-weight:800;}}
#     .muted-status{{display:inline-block;border:1px solid #405570;background:#1B2B40;color:#AFC1D5;border-radius:25px;padding:6px 10px;font-size:10px;font-weight:800;}}
#     </style>""", unsafe_allow_html=True)

# @st.cache_resource
# def load_bundle(path): return joblib.load(path)

# @st.cache_data(show_spinner=False)
# def read_project(path):
#     p=Path(path)
#     return pd.read_csv(p,sep="\\t" if p.suffix.lower() in (".tsv",".txt") else ",")

# @st.cache_data(show_spinner=False)
# def read_upload(data,name):
#     return pd.read_csv(io.BytesIO(data),sep="\\t" if Path(name).suffix.lower() in (".tsv",".txt") else ",")

# def make_hero(title,desc):
#     st.markdown(f'<div class="hero"><div class="eyebrow">{tr("tag").upper()}</div><div class="hero-title">{html.escape(title)}</div><div class="hero-desc">{html.escape(desc)}</div></div>',unsafe_allow_html=True)

# def predict(bundle,df):
#     cols=bundle.get("feature_columns")
#     if not isinstance(cols,(list,tuple)) or not cols: raise ValueError("Model bundle has no valid feature_columns.")
#     missing=[c for c in cols if c not in df.columns]
#     if missing: raise ValueError(f"Missing {len(missing)} features: {', '.join(missing[:15])}")
#     X=df.loc[:,cols].copy()
#     for c in cols: X[c]=pd.to_numeric(X[c],errors="coerce")
#     empty=X.columns[X.isna().all()].tolist()
#     if empty: raise ValueError(f"Entirely empty features: {', '.join(empty[:15])}")
#     prob=bundle["pipeline"].predict_proba(X)[:,1]
#     cut=float(bundle.get("threshold",.5))
#     out=df.copy()
#     out["Confusion_Probability"]=prob
#     out["Predicted_Confusion"]=(prob>=cut).astype(int)
#     out["Prediction_Label"]=np.where(out["Predicted_Confusion"].eq(1),tr("positive"),tr("negative"))
#     return out,cut

# if "lang" not in st.session_state: st.session_state.lang="en"
# with st.sidebar:
#     st.markdown('<div style="font-size:30px">🧠</div><div class="brand">DUX-AWARE</div><div class="brand-sub">INTELLIGENCE PLATFORM</div>',unsafe_allow_html=True)
#     lang_name=st.selectbox(tr("language"),list(LANGS),index=list(LANGS.values()).index(st.session_state.lang),key="lang_choice")
#     if LANGS[lang_name]!=st.session_state.lang:
#         st.session_state.lang=LANGS[lang_name]; st.rerun()
# theme()
# page_keys=["overview","detection","explorer","models","explain","live"]
# page_names=[tr(x) for x in ("overview","detection","explorer","models","explain","live")]
# with st.sidebar:
#     st.markdown("---")
#     st.markdown(f"**{tr('workspace')}**")
#     chosen=st.radio("nav",page_names,label_visibility="collapsed",key=f"nav_{st.session_state.lang}")
#     page=page_keys[page_names.index(chosen)]
#     st.markdown("---")
#     model_name=st.selectbox(tr("model"),[tr("any"),tr("moderate")],key=f"model_{st.session_state.lang}")
#     model_key="any_positive" if model_name==tr("any") else "moderate_or_higher_33"
#     st.markdown("---")
#     st.caption("DUX DATASET · XGBOOST · 77 FEATURES")
#     st.caption(tr("footer"))

# bundle=None; model_error=None
# try:
#     mp=MODEL_PATHS[model_key]
#     if not mp.exists(): raise FileNotFoundError(str(mp))
#     bundle=load_bundle(str(mp))
# except Exception as e: model_error=str(e)
# features=bundle.get("feature_columns",[]) if bundle else []
# threshold=float(bundle.get("threshold",.5)) if bundle else None

# h1,h2=st.columns([3,1])
# with h1: st.markdown(f'<div class="kicker">{tr("tag").upper()}</div>',unsafe_allow_html=True)
# with h2: st.markdown(f'<div style="text-align:right"><span class="{"status" if bundle else "muted-status"}">● {tr("connected") if bundle else tr("unavailable")}</span></div>',unsafe_allow_html=True)
# if model_error: st.error(f"{tr('load_error')}: {model_error}")

# if page=="overview":
#     make_hero(tr("hero"),tr("desc"))
#     st.markdown(f'<div class="kicker">{tr("research").upper()}</div>',unsafe_allow_html=True)
#     st.caption(tr("research_desc"))
#     a,b,c,d=st.columns(4)
#     a.metric(tr("features"),len(features) if bundle else "—")
#     b.metric(tr("active"),"XGBoost" if bundle else "—")
#     c.metric(tr("threshold"),f"{threshold:.4f}" if threshold is not None else "—")
#     d.metric(tr("window"),f"{bundle.get('window_seconds','—')} s" if bundle else "—")
#     left,right=st.columns([1.25,1])
#     with left:
#         st.markdown(f'<div class="kicker">{tr("workspace")}</div>',unsafe_allow_html=True)
#         items=[(tr("detection"),"01","Run the trained model on processed DUX windows.",True),(tr("explorer"),"02","Inspect dataset structure and feature distributions.",True),(tr("models"),"03","Inspect model metadata and exact input schema.",True),(tr("explain"),"04","Review SHAP research artefacts.",True),(tr("live"),"05",tr("live_desc"),False)]
#         for title,num,desc,ready in items:
#             st.markdown(f'<div class="tile"><div class="tile-num">{num}</div><div class="tile-title">{html.escape(title)} <span style="float:right" class="{"status" if ready else "muted-status"}">{tr("ready") if ready else tr("planned_label")}</span></div><div class="tile-desc">{html.escape(desc)}</div></div>',unsafe_allow_html=True)
#     with right:
#         st.markdown(f'<div class="kicker">{tr("model_spec")}</div>',unsafe_allow_html=True)
#         if bundle:
#             st.json({"algorithm":"XGBoost","target_definition":bundle.get("target_definition"),"target_column":bundle.get("target_column"),"window_seconds":bundle.get("window_seconds"),"threshold":threshold,"feature_count":len(features)})
#         else: st.warning(tr("no_model"))
#     st.info(tr("note"))

# elif page=="detection":
#     make_hero(tr("detection"),"Run the selected trained XGBoost bundle on its matching processed DUX window dataset.")
#     if not bundle: st.error(tr("no_model")); st.stop()
#     a,b,c=st.columns(3); a.metric(tr("active"),"XGBoost"); b.metric(tr("features"),len(features)); c.metric(tr("threshold"),f"{threshold:.5f}")
#     st.markdown(f'<div class="kicker">{tr("input")}</div>',unsafe_allow_html=True)
#     source=st.radio(tr("source"),[tr("project"),tr("upload")],horizontal=True,key=f"source_{st.session_state.lang}")
#     df=None; dataset_name=""
#     if source==tr("project"):
#         path=DATASET_PATHS[model_key]
#         if path.exists():
#             st.caption(str(path))
#             if st.button(tr("project"),type="primary",use_container_width=True):
#                 try: st.session_state["dux_df"]=read_project(str(path)); st.session_state["dux_name"]=path.name
#                 except Exception as e: st.error(f"{tr('data_error')}: {e}")
#             df=st.session_state.get("dux_df"); dataset_name=st.session_state.get("dux_name","")
#         else: st.warning(tr("project_missing")); st.caption(str(path))
#     else:
#         up=st.file_uploader(tr("upload"),type=["csv","tsv","txt"],key="detect_upload")
#         if up:
#             try: df=read_upload(up.getvalue(),up.name); dataset_name=up.name; st.session_state["dux_df"]=df; st.session_state["dux_name"]=up.name
#             except Exception as e: st.error(f"{tr('data_error')}: {e}")
#     if df is not None:
#         st.success(f"{dataset_name} · {len(df):,} rows × {len(df.columns)} columns")
#         missing=[x for x in features if x not in df.columns]
#         if missing: st.error(f"{tr('missing')}: {len(missing)}"); st.code("\\n".join(missing))
#         else:
#             st.success(tr("all")); st.caption(tr("integrity_ok"))
#             if st.button(tr("run"),type="primary",use_container_width=True):
#                 try:
#                     with st.spinner(tr("running")): result,cut=predict(bundle,df)
#                     st.session_state["dux_result"]=result; st.session_state["dux_result_model"]=model_key
#                 except Exception as e: st.error(f"{tr('data_error')}: {e}")
#     result=st.session_state.get("dux_result")
#     if result is not None:
#         if st.session_state.get("dux_result_model")!=model_key: st.warning("Select the matching model and run detection again.")
#         else:
#             pos=int(result["Predicted_Confusion"].sum()); total=len(result); neg=total-pos
#             x1,x2,x3,x4=st.columns(4); x1.metric(tr("rows"),f"{total:,}"); x2.metric(tr("signals"),f"{pos:,}"); x3.metric(tr("none"),f"{neg:,}"); x4.metric(tr("mean"),f"{result['Confusion_Probability'].mean():.4f}")
#             l,r=st.columns(2)
#             with l:
#                 fig=px.pie(names=[tr("positive"),tr("negative")],values=[pos,neg],hole=.65,color_discrete_sequence=["#FF7D91","#4DE0D0"],title=tr("distribution"))
#                 st.plotly_chart(fig,use_container_width=True)
#             with r:
#                 fig=px.histogram(result,x="Confusion_Probability",nbins=40,title=tr("prob_dist"),color_discrete_sequence=["#79A7FF"])
#                 fig.add_vline(x=threshold,line_dash="dash",line_color="#FFC477")
#                 st.plotly_chart(fig,use_container_width=True)
#             st.markdown(f'<div class="kicker">{tr("records")}</div>',unsafe_allow_html=True)
#             st.dataframe(result,use_container_width=True,height=420)
#             st.download_button(tr("download"),result.to_csv(index=False).encode("utf-8-sig"),f"DUX_Aware_{model_key}_predictions.csv","text/csv")

# elif page=="explorer":
#     make_hero(tr("explorer"),"Explore processed research data, missingness and feature distributions.")
#     up=st.file_uploader(tr("upload"),type=["csv","tsv","txt"],key="explore_upload")
#     if up:
#         try: st.session_state["explore_df"]=read_upload(up.getvalue(),up.name)
#         except Exception as e: st.error(f"{tr('data_error')}: {e}")
#     df=st.session_state.get("explore_df")
#     if df is not None:
#         a,b,c,d=st.columns(4); a.metric(tr("rows"),f"{len(df):,}"); b.metric(tr("columns"),len(df.columns)); c.metric(tr("missing_values"),int(df.isna().sum().sum())); d.metric(tr("numeric"),len(df.select_dtypes(include=np.number).columns))
#         l,r=st.columns(2)
#         with l:
#             miss=df.isna().sum().sort_values(ascending=False).head(15).rename_axis("Feature").reset_index(name="Missing")
#             fig=px.bar(miss,x="Missing",y="Feature",orientation="h",title=tr("missing_values"),color="Missing",color_continuous_scale="Teal")
#             st.plotly_chart(fig,use_container_width=True)
#         with r:
#             numeric=df.select_dtypes(include=np.number)
#             if len(numeric.columns):
#                 col=st.selectbox(tr("choose"),list(numeric.columns))
#                 fig=px.histogram(df,x=col,nbins=40,title=col,color_discrete_sequence=["#4DE0D0"])
#                 st.plotly_chart(fig,use_container_width=True)
#         st.markdown(f'<div class="kicker">{tr("preview")}</div>',unsafe_allow_html=True); st.dataframe(df.head(100),use_container_width=True,height=400)
#     else: st.info(tr("not_loaded"))

# elif page=="models":
#     make_hero(tr("models"),tr("schema_desc"))
#     if not bundle: st.error(tr("no_model")); st.stop()
#     a,b,c,d=st.columns(4); a.metric(tr("algorithm"),"XGBoost"); b.metric(tr("features"),len(features)); c.metric(tr("window"),f"{bundle.get('window_seconds','—')} s"); d.metric(tr("threshold"),f"{threshold:.5f}")
#     l,r=st.columns(2)
#     with l:
#         st.markdown(f'<div class="kicker">{tr("model_spec")}</div>',unsafe_allow_html=True)
#         st.json({"target_definition":bundle.get("target_definition"),"target_column":bundle.get("target_column"),"training_sessions":bundle.get("training_sessions"),"best_params":bundle.get("best_params")})
#     with r:
#         path=MODEL_PATHS[model_key]; st.markdown(f'<div class="kicker">{tr("model_file")}</div>',unsafe_allow_html=True); st.code(str(path))
#         if path.exists(): st.success(f"{tr('exists')} · {path.stat().st_size/(1024*1024):.2f} MB")
#         else: st.error(tr("not_exists"))
#     st.markdown(f'<div class="kicker">{tr("schema")}</div>',unsafe_allow_html=True); st.caption(tr("schema_desc"))
#     schema=pd.DataFrame({"Index":range(1,len(features)+1),"Feature":features}); st.dataframe(schema,use_container_width=True,height=430)
#     st.download_button(tr("download_schema"),schema.to_csv(index=False).encode("utf-8-sig"),"DUX_Model_Feature_Schema.csv","text/csv")

# elif page=="explain":
#     make_hero(tr("explain"),tr("shap_desc"))
#     folder="any_positive" if model_key=="any_positive" else "moderate_or_higher_33"
#     dirs=[PROJECT_DIR/"08_Advanced_XGBoost_Research"/folder,PROJECT_DIR/"09_SHAP_Dependence_Analysis"/folder]
#     candidates=[d/"SHAP_global_importance.csv" for d in dirs]+[d/"SHAP_feature_importance.csv" for d in dirs]
#     shap_file=next((p for p in candidates if p.exists() and p.stat().st_size>0),None)
#     if shap_file:
#         try:
#             sdf=pd.read_csv(shap_file); st.dataframe(sdf.head(30),use_container_width=True)
#             nums=sdf.select_dtypes(include=np.number).columns.tolist()
#             name=next((c for c in sdf.columns if c.lower() in ("feature","feature_name","name")),sdf.columns[0])
#             val=next((c for c in nums if "shap" in c.lower() or "importance" in c.lower()),nums[0] if nums else None)
#             if val:
#                 chart=sdf.nlargest(20,val); fig=px.bar(chart,x=val,y=name,orientation="h",title="Top SHAP features",color=val,color_continuous_scale="Teal")
#                 st.plotly_chart(fig,use_container_width=True)
#         except Exception as e: st.warning(f"{tr('shap_missing')} ({e})")
#     else: st.info(tr("shap_missing"))
#     for d in dirs:
#         img=d/"SHAP_Summary_1500.png"
#         if img.exists() and img.stat().st_size>0: st.image(str(img),caption=img.name,use_container_width=True)

# elif page=="live":
#     make_hero(tr("live"),tr("live_desc"))
#     st.warning(tr("planned"))
#     st.markdown(f'<div class="kicker">{tr("privacy").upper()}</div><div class="tile"><div class="tile-title">{tr("privacy")}</div><div class="tile-desc">{tr("privacy_desc")}</div></div>',unsafe_allow_html=True)
#     steps=[tr("consent"),tr("events"),tr("windows"),tr("engineering"),tr("inference"),tr("support")]
#     for i,s in enumerate(steps,1):
#         st.markdown(f'<div class="tile"><span class="tile-num">0{i}</span><span class="tile-title" style="margin-left:14px">{html.escape(s)}</span></div>',unsafe_allow_html=True)

# st.markdown("---")
# f1,f2=st.columns(2)
# with f1: st.caption("DUX-AWARE INTELLIGENCE PLATFORM · RESEARCH PROTOTYPE")
# with f2: st.caption(tr("footer"))














# from pathlib import Path
# import io
# import joblib
# import numpy as np
# import pandas as pd
# import streamlit as st
# import plotly.express as px
# import plotly.graph_objects as go
# import streamlit.components.v1 as components
# import time
# import json


# # 1. CONFIGURATION


# st.set_page_config(
#     page_title="DUX-Aware Intelligence Platform",
#     page_icon="🧠",
#     layout="wide",
#     initial_sidebar_state="expanded"
# )

# APP_DIR = Path(__file__).resolve().parent

# PROJECT_DIR = APP_DIR.parent

# # Browser-based, consent-gated interaction collector. The component is
# # generated locally so the app remains easy to install as a two-file bundle.
# LIVE_COMPONENT_DIR = APP_DIR / "live_collector"
# LIVE_COMPONENT_DIR.mkdir(exist_ok=True)
# LIVE_COMPONENT_HTML = r"""<!doctype html>
# <html><head><meta charset="utf-8">
# <style>
# html,body{margin:0;background:#0b1120;color:#e8f0fa;font-family:Inter,Arial,sans-serif}
# .wrap{border:1px solid #26364d;border-radius:16px;padding:14px;background:linear-gradient(145deg,#111c2e,#101a30)}
# .top{display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;color:#9fb2c9;font-size:12px}
# .dot{display:inline-block;width:8px;height:8px;border-radius:50%;background:#42d6a4;margin-right:7px}
# canvas{display:block;width:100%;height:360px;background:radial-gradient(ellipse at center,#14253c,#080f1d);border-radius:12px;touch-action:none;cursor:crosshair}
# .hint{font-size:12px;color:#8ea3bb;margin-top:10px;line-height:1.5}
# </style></head><body>
# <div class="wrap">
#  <div class="top"><span id="status">COLLECTOR READY · CONSENT REQUIRED</span><span id="count">0 events</span></div>
#  <canvas id="pad" width="1100" height="440" tabindex="0" aria-label="Interaction capture area"></canvas>
#  <div class="hint" id="hint">When monitoring is started, move and click inside this area. Keyboard timing is captured only while this area is focused; actual keys and typed text are never stored.</div>
# </div>
# <script>
# (function(){
#  const canvas=document.getElementById('pad'),ctx=canvas.getContext('2d');
#  const status=document.getElementById('status'),count=document.getElementById('count');
#  let active=false, events=[], sent=0, lastMove=0, downKeys=new Map(), seq=0, sessionStart=0;
#  let points=[], clicks=[];
#  function post(type,value){
#    window.parent.postMessage({isStreamlitMessage:true,type:type,...value},"*");
#  }
#  function ready(){post("streamlit:componentReady",{apiVersion:1});post("streamlit:setFrameHeight",{height:485});}
#  function render(args){
#    const cfg=(args&&args.args)||{};
#    const lang=cfg.lang||'en';
#    const labels={
#      en:{ready:'COLLECTOR READY · CONSENT REQUIRED',live:'● LIVE CAPTURE ACTIVE',hint:'When monitoring is started, move and click inside this area. Keyboard timing is captured only while this area is focused; actual keys and typed text are never stored.',events:'events'},
#      ar:{ready:'أداة الجمع جاهزة · تتطلب الموافقة',live:'● الجمع المباشر نشط',hint:'بعد بدء المراقبة، حرّك المؤشر وانقر داخل هذه المنطقة. يُلتقط توقيت لوحة المفاتيح فقط عندما تكون المنطقة نشطة، ولا تُحفظ المفاتيح الفعلية أو النصوص المكتوبة.',events:'أحداث'},
#      zh:{ready:'采集器就绪 · 需要用户同意',live:'● 实时采集已启动',hint:'开始监测后，请在此区域内移动并点击。仅当此区域获得焦点时记录键盘时间，不会保存实际按键或输入文本。',events:'个事件'}
#    }[lang]||null;
#    const was=active; active=!!cfg.active;
#    if(labels){document.getElementById('hint').textContent=labels.hint;count.textContent='0 '+labels.events;}
#    if(active&&!was){events=[];sent=0;points=[];clicks=[];downKeys.clear();sessionStart=performance.now();seq=0;}
#    status.textContent=active?labels.live:labels.ready;
#    status.style.color=active?"#42d6a4":"#9fb2c9";
#    draw();
#  }
#  window.addEventListener("message",e=>{
#    if(e.data && e.data.type==="streamlit:render") render(e.data);
#  });
#  function record(type,x=null,y=null,extra={}){
#    if(!active)return;
#    const item={t:Math.round(performance.now()-sessionStart),type,x,y,...extra};
#    events.push(item);
#    if(events.length>12000)events=events.slice(-12000);
#  }
#  function pos(e){const r=canvas.getBoundingClientRect();return {x:Math.max(0,Math.min(1,(e.clientX-r.left)/r.width)),y:Math.max(0,Math.min(1,(e.clientY-r.top)/r.height))};}
#  canvas.addEventListener('pointermove',e=>{
#    if(!active)return; const p=pos(e);record('move',p.x,p.y);points.push([p.x*1100,p.y*440]);
#    if(points.length>1800)points.shift();draw();
#  });
#  canvas.addEventListener('pointerdown',e=>{
#    if(!active)return;canvas.focus();const p=pos(e);record('click',p.x,p.y,{button:e.button});
#    clicks.push([p.x*1100,p.y*440]);draw();
#  });
#  canvas.addEventListener('keydown',e=>{
#    if(!active)return;e.preventDefault();const now=performance.now();
#    if(!downKeys.has(e.code)){downKeys.set(e.code,now);record('key_down');}
#  });
#  canvas.addEventListener('keyup',e=>{
#    if(!active)return;e.preventDefault();const now=performance.now(),start=downKeys.get(e.code);
#    if(start!==undefined){record('key_up',null,null,{hold_ms:Math.max(0,now-start)});downKeys.delete(e.code);}
#  });
#  function draw(){
#    ctx.clearRect(0,0,1100,440);
#    ctx.strokeStyle='rgba(67,217,206,.08)';ctx.lineWidth=1;
#    for(let x=0;x<1100;x+=55){ctx.beginPath();ctx.moveTo(x,0);ctx.lineTo(x,440);ctx.stroke();}
#    for(let y=0;y<440;y+=55){ctx.beginPath();ctx.moveTo(0,y);ctx.lineTo(1100,y);ctx.stroke();}
#    if(points.length>1){ctx.beginPath();points.forEach((p,i)=>i?ctx.lineTo(p[0],p[1]):ctx.moveTo(p[0],p[1]));
#      ctx.strokeStyle='#43d9ce';ctx.lineWidth=3;ctx.shadowColor='#43d9ce';ctx.shadowBlur=12;ctx.stroke();ctx.shadowBlur=0;}
#    clicks.forEach(p=>{ctx.beginPath();ctx.arc(p[0],p[1],7,0,Math.PI*2);ctx.fillStyle='#b39aff';ctx.fill();ctx.strokeStyle='#fff';ctx.stroke();});
#    if(points.length){const p=points[points.length-1];ctx.beginPath();ctx.arc(p[0],p[1],9,0,Math.PI*2);ctx.fillStyle='#42d6a4';ctx.fill();ctx.strokeStyle='#e8f0fa';ctx.lineWidth=2;ctx.stroke();}
#    count.textContent=events.length+' '+(labels?labels.events:'events');
#  }
#  function flush(){
#    if(!active || sent>=events.length)return;
#    const batch=events.slice(sent);sent=events.length;seq++;
#    post("streamlit:setComponentValue",{value:{seq,events:batch,elapsed_ms:Math.round(performance.now()-sessionStart)}});
#  }
#  setInterval(flush,700);
#  ready();
# })();
# </script></body></html>"""
# (LIVE_COMPONENT_DIR / "index.html").write_text(LIVE_COMPONENT_HTML, encoding="utf-8")
# dux_live_component = components.declare_component("dux_aware_live_collector", path=str(LIVE_COMPONENT_DIR))

# MODEL_PATHS = {
#     "Any Positive": (
#         PROJECT_DIR / "08_Advanced_XGBoost_Research"
#         / "any_positive" / "FINAL_XGBOOST_MODEL.joblib"
#     ),
#     "Moderate or Higher (33)": (
#         PROJECT_DIR / "08_Advanced_XGBoost_Research"
#         / "moderate_or_higher_33" / "FINAL_XGBOOST_MODEL.joblib"
#     )
# }

# COLORS = {
#     "background": "#0B1120",
#     "surface": "#111C2E",
#     "surface2": "#17253A",
#     "border": "#26364D",
#     "text": "#E8F0FA",
#     "muted": "#8EA3BB",
#     "cyan": "#43D9CE",
#     "blue": "#789BFF",
#     "purple": "#B39AFF",
#     "green": "#42D6A4",
#     "orange": "#FFB86B",
#     "red": "#FF7185"
# }



# # 2. COMPLETE INTERFACE LOCALISATION (EN / AR / ZH-CN)


# LANGUAGES = {"English": "en", "العربية": "ar", "中文（简体）": "zh"}
# UI_TRANSLATIONS = {
# "en": {},
# "ar": {
# "Interface language":"لغة الواجهة","WORKSPACE":"مساحة العمل",
# "Overview":"نظرة عامة","Detection Studio":"مختبر الكشف",
# "Dataset Explorer":"مستكشف البيانات","Model Intelligence":"ذكاء النماذج",
# "Live Interaction":"التفاعل المباشر","Active detection model":"نموذج الكشف النشط",
# "DUX-AWARE":"DUX-AWARE","INTELLIGENCE PLATFORM":"منصة الذكاء",
# "HUMAN INTERACTION ANALYTICS":"تحليلات التفاعل البشري",
# "MODEL CONNECTED":"النموذج متصل","MODEL UNAVAILABLE":"النموذج غير متاح",
# "Model loading error:":"خطأ في تحميل النموذج:",
# "Understand Interaction.<br>Support Better Learning.":"افهم التفاعل.<br>وادعم تعلماً أفضل.",
# "An intelligent research platform that analyses interaction behaviour using machine learning to identify signals associated with confusion in the DUX dataset.":"منصة بحثية ذكية تحلل سلوك التفاعل باستخدام التعلم الآلي لاكتشاف الإشارات المرتبطة بالارتباك في مجموعة بيانات DUX.",
# "Platform at a glance":"نظرة عامة على المنصة","Current model integration and research environment.":"تكامل النموذج وبيئة البحث الحالية.",
# "Engineered Features":"الخصائص المُهندسة","Model input dimensions":"أبعاد مدخلات النموذج",
# "Integrated Models":"النماذج المدمجة","Trained XGBoost bundles":"حزمتا XGBoost مدرّبتان",
# "Decision Threshold":"عتبة القرار","Dataset Status":"حالة مجموعة البيانات",
# "Not loaded":"لم يتم التحميل","Upload a dataset in Detection Studio":"ارفع مجموعة بيانات في مختبر الكشف",
# "Intelligence workspace":"مساحة عمل الذكاء","Navigate through the research and analysis modules.":"تنقّل بين وحدات البحث والتحليل.",
# "Run trained models on processed DUX windows.":"شغّل النماذج المدرّبة على نوافذ DUX المعالجة.",
# "Inspect behavioural windows and data structure.":"افحص نوافذ السلوك وبنية البيانات.",
# "Review model architecture and parameters.":"راجع بنية النموذج ومعاملاته.",
# "Future real-time interaction collection.":"جمع التفاعلات مستقبلاً في الوقت الفعلي.",
# "READY":"جاهز","PLANNED":"مخطط له","Model configuration":"إعدادات النموذج",
# "Active research model.":"نموذج البحث النشط.","ACTIVE MODEL":"النموذج النشط",
# "● Successfully loaded":"● تم التحميل بنجاح","FEATURE DIMENSIONS":"أبعاد الخصائص",
# "Expected input columns":"أعمدة الإدخال المتوقعة","The active model could not be loaded.":"تعذر تحميل النموذج النشط.",
# "Research note: DUX-Aware identifies signals associated with the dataset's operational confusion labels. Predictions are not psychological or clinical diagnoses.":"ملاحظة بحثية: يحدد DUX-Aware إشارات مرتبطة بتسميات الارتباك التشغيلية في البيانات. التنبؤات ليست تشخيصاً نفسياً أو طبياً.",
# "Execute trained XGBoost models on processed 5-second DUX windows and inspect prediction probabilities.":"شغّل نماذج XGBoost المدرّبة على نوافذ DUX المعالجة ذات الخمس ثوانٍ وافحص احتمالات التنبؤ.",
# "Load a valid model before running detection.":"حمّل نموذجاً صالحاً قبل تشغيل الكشف.",
# "Active Model":"النموذج النشط","Input Features":"خصائص الإدخال",
# "Input data":"بيانات الإدخال","Upload a processed dataset containing the exact 77 model features.":"ارفع مجموعة بيانات معالجة تحتوي على الخصائص الـ77 المطابقة للنموذج.",
# "Select processed DUX windows":"اختر نوافذ DUX المعالجة","Dataset loaded:":"تم تحميل البيانات:",
# "All model input features are available.":"جميع خصائص إدخال النموذج متوفرة.",
# "Dataset is missing":"مجموعة البيانات ينقصها","required features.":"من الخصائص المطلوبة.",
# "▶  EXECUTE DETECTION":"▶ تشغيل الكشف","Running XGBoost inference...":"جارٍ تنفيذ استدلال XGBoost...",
# "Inference completed.":"اكتمل الاستدلال.","Could not read the uploaded dataset.":"تعذرت قراءة مجموعة البيانات المرفوعة.",
# "These results were generated by a different model. Run detection again to use the currently selected model.":"تم إنشاء هذه النتائج باستخدام نموذج مختلف. أعد الكشف لاستخدام النموذج المحدد حالياً.",
# "Detection results":"نتائج الكشف","Predictions generated by the selected trained model.":"التنبؤات الناتجة عن النموذج المدرّب المحدد.",
# "Total Windows":"إجمالي النوافذ","Confusion Signals":"إشارات الارتباك","No Signal":"لا توجد إشارة",
# "Mean Probability":"متوسط الاحتمال","Confusion Signal":"إشارة ارتباك","No Confusion Signal":"لا توجد إشارة ارتباك",
# "Prediction Distribution":"توزيع التنبؤات","Prediction Probability Distribution":"توزيع احتمالات التنبؤ",
# "Decision threshold":"عتبة القرار","Prediction table":"جدول التنبؤات",
# "⬇ Download prediction results":"⬇ تنزيل نتائج التنبؤ","Dataset Explorer":"مستكشف البيانات",
# "Explore processed behavioural windows, inspect features, and understand the structure of the DUX dataset.":"استكشف نوافذ السلوك المعالجة وافحص الخصائص وافهم بنية مجموعة بيانات DUX.",
# "Upload a DUX dataset for exploration":"ارفع مجموعة بيانات DUX لاستكشافها","Dataset profile":"ملف تعريف البيانات",
# "Rows":"الصفوف","Columns":"الأعمدة","Missing Values":"القيم المفقودة","Numeric Features":"الخصائص الرقمية",
# "Missing Values by Feature":"القيم المفقودة حسب الخاصية","Top Features by Variance":"أعلى الخصائص حسب التباين",
# "Feature inspection":"فحص الخصائص","Choose a numerical feature":"اختر خاصية رقمية",
# "Dataset preview":"معاينة مجموعة البيانات","Dataset exploration failed.":"فشل استكشاف مجموعة البيانات.",
# "Upload a processed dataset to inspect its structure. No sample data is generated automatically.":"ارفع مجموعة بيانات معالجة لفحص بنيتها. لا يتم إنشاء بيانات تجريبية تلقائياً.",
# "Inspect the trained XGBoost model, feature schema, decision threshold and training metadata.":"افحص نموذج XGBoost المدرّب ومخطط الخصائص وعتبة القرار وبيانات التدريب الوصفية.",
# "The selected model is unavailable.":"النموذج المحدد غير متاح.","Model specification":"مواصفات النموذج",
# "Algorithm":"الخوارزمية","Feature Count":"عدد الخصائص","Window Duration":"مدة النافذة",
# "Model metadata":"البيانات الوصفية للنموذج","Target definition":"تعريف الهدف","Target column":"عمود الهدف",
# "Window duration":"مدة النافذة","Model file":"ملف النموذج","Model File Size":"حجم ملف النموذج",
# "Model file exists.":"ملف النموذج موجود.","Feature schema":"مخطط الخصائص",
# "The exact feature names expected by the trained pipeline.":"أسماء الخصائص الدقيقة التي يتوقعها مسار النموذج المدرّب.",
# "Feature Index":"ترتيب الخاصية","Feature Name":"اسم الخاصية",
# "⬇ Download model feature schema":"⬇ تنزيل مخطط خصائص النموذج",
# "Explainable AI and SHAP-based feature attribution will be integrated after validating the inference data and background samples against the exact model pipeline.":"سيتم دمج الذكاء الاصطناعي القابل للتفسير وتحليل SHAP بعد التحقق من بيانات الاستدلال والعينات المرجعية وفق مسار النموذج الدقيق.",
# "A future real-time behavioural analysis environment for consent-based interaction monitoring.":"بيئة مستقبلية لتحليل السلوك في الوقت الفعلي ومراقبة التفاعل بموافقة المستخدم.",
# "COLLECTOR NOT CONNECTED":"أداة الجمع غير متصلة","Live monitoring architecture":"بنية المراقبة المباشرة",
# "The planned pipeline for real-time model inference.":"المسار المخطط لاستدلال النموذج في الوقت الفعلي.",
# "User Consent":"موافقة المستخدم","Explicit permission before collection.":"إذن صريح قبل جمع البيانات.",
# "Event Collection":"جمع الأحداث","Capture interaction timing and permitted behavioural events.":"التقاط توقيت التفاعل والأحداث السلوكية المسموح بها.",
# "5-Second Windows":"نوافذ خمس ثوانٍ","Organise events into the research window duration.":"تنظيم الأحداث ضمن نوافذ البحث الزمنية.",
# "Feature Engineering":"هندسة الخصائص","Generate the exact 77 training features.":"إنشاء خصائص التدريب الـ77 المطابقة.",
# "Model Inference":"استدلال النموذج","Run the selected XGBoost pipeline.":"تشغيل مسار XGBoost المحدد.",
# "Adaptive Support":"الدعم التكيفي","Provide appropriate learning support.":"تقديم دعم تعليمي مناسب.",
# "Privacy and user control":"الخصوصية وتحكم المستخدم",
# "The collector must never record typed text, actual key values, passwords or form contents.":"يجب ألا تسجل أداة الجمع النص المكتوب أو قيم المفاتيح الفعلية أو كلمات المرور أو محتوى النماذج.",
# "Real-time monitoring is not active. No interaction is currently being collected.":"المراقبة الفورية غير مفعّلة. لا يتم جمع أي تفاعل حالياً.",
# "DUX-AWARE INTELLIGENCE PLATFORM · RESEARCH PROTOTYPE":"منصة DUX-AWARE للذكاء · نموذج بحثي أولي",
# "Machine Learning-Based Behavioural Signal Analysis":"تحليل الإشارات السلوكية باستخدام التعلم الآلي",
# "Not specified":"غير محدد","No sample data is generated automatically.":"لا يتم إنشاء بيانات تجريبية تلقائياً.",
# "Live session control":"التحكم بالجلسة المباشرة",
# "I understand and consent to collecting pointer events and keyboard timing in the interaction area. No typed content or actual key values will be stored.":"أفهم وأوافق على جمع أحداث المؤشر وتوقيت لوحة المفاتيح داخل منطقة التفاعل. لن يتم حفظ النص المكتوب أو قيم المفاتيح الفعلية.",
# "▶ Start live session":"▶ بدء الجلسة المباشرة",
# "■ Stop session":"■ إيقاف الجلسة",
# "Reset session data":"إعادة ضبط بيانات الجلسة",
# "Live interaction intelligence":"ذكاء التفاعل المباشر",
# "Session duration":"مدة الجلسة",
# "Captured events":"الأحداث الملتقطة",
# "Movement events":"أحداث الحركة",
# "Click events":"أحداث النقر",
# "Neural Interaction Trace":"مسار التفاعل العصبي",
# "The trace is reconstructed from real pointer events captured inside the consented canvas. Purple points represent clicks; the green point is the latest cursor position.":"يُعاد بناء المسار من أحداث المؤشر الفعلية الملتقطة داخل مساحة التفاعل المصرّح بها. تمثل النقاط البنفسجية النقرات وتمثل النقطة الخضراء أحدث موضع للمؤشر.",
# "Mouse trajectory":"مسار الماوس",
# "Current cursor":"موضع المؤشر الحالي",
# "Normalised vertical position":"الموضع الرأسي المعياري",
# "Normalised horizontal position":"الموضع الأفقي المعياري",
# "Five-second Interaction Windows":"نوافذ التفاعل ذات الخمس ثوانٍ",
# "Event count":"عدد الأحداث",
# "Click count":"عدد النقرات",
# "Events":"الأحداث",
# "Clicks":"النقرات",
# "Start a session, then move and click inside the canvas to create your live interaction trace.":"ابدأ الجلسة ثم حرّك الماوس وانقر داخل المساحة لإنشاء مسار التفاعل المباشر.",
# "Five-second windows will appear as events are collected.":"ستظهر نوافذ الخمس ثوانٍ أثناء جمع الأحداث.",
# "Model inference readiness":"جاهزية استدلال النموذج",
# "The selected trained model is unavailable. Live inference cannot run until the model bundle is loaded.":"النموذج المدرّب المحدد غير متاح. لا يمكن تشغيل الاستدلال المباشر حتى يتم تحميل حزمة النموذج.",
# "Required model features":"خصائص النموذج المطلوبة",
# "Research integrity: the browser collector currently produces event-level traces and descriptive five-second summaries. It does not yet reproduce the audited 77-feature DUX feature-engineering pipeline. Therefore, live XGBoost predictions are intentionally disabled rather than feeding guessed or fabricated feature values into the trained model.":"نزاهة البحث: تنتج أداة الجمع الحالية مسارات على مستوى الأحداث وملخصات وصفية كل خمس ثوانٍ، لكنها لا تعيد بعد تنفيذ مسار هندسة خصائص DUX المدقق ذي الـ77 خاصية. لذلك تم تعطيل تنبؤات XGBoost المباشرة عمدًا بدل تمرير قيم تخمينية أو مصطنعة إلى النموذج المدرّب.",
# "Offline inference on validated 77-feature DUX windows remains available in Detection Studio. The live engine must be connected to the exact audited feature builder before predictions can be enabled.":"لا يزال الاستدلال غير المباشر على نوافذ DUX الموثقة ذات الـ77 خاصية متاحًا في مختبر الكشف. يجب ربط المحرك المباشر بمولد الخصائص المدقق نفسه قبل تفعيل التنبؤات.",
# "⬇ Download captured event data (CSV)":"⬇ تنزيل بيانات الأحداث الملتقطة (CSV)",
# "⬇ Download five-second interaction summary (CSV)":"⬇ تنزيل ملخص التفاعل كل خمس ثوانٍ (CSV)",
# "Live capture is active. This page refreshes as interaction batches arrive. Use Stop session to end collection.":"الجمع المباشر نشط. يتم تحديث الصفحة عند وصول دفعات الأحداث. استخدم إيقاف الجلسة لإنهاء الجمع."
# },
# "zh": {
# "Interface language":"界面语言","WORKSPACE":"工作区","Overview":"总览","Detection Studio":"检测实验室",
# "Dataset Explorer":"数据集浏览器","Model Intelligence":"模型智能分析","Live Interaction":"实时交互",
# "Active detection model":"当前检测模型","INTELLIGENCE PLATFORM":"智能平台","HUMAN INTERACTION ANALYTICS":"人机交互分析",
# "MODEL CONNECTED":"模型已连接","MODEL UNAVAILABLE":"模型不可用","Platform at a glance":"平台概览",
# "Current model integration and research environment.":"当前模型集成与研究环境。",
# "Engineered Features":"工程特征","Model input dimensions":"模型输入维度","Integrated Models":"集成模型",
# "Trained XGBoost bundles":"已训练的 XGBoost 模型包","Decision Threshold":"决策阈值","Dataset Status":"数据集状态",
# "Not loaded":"尚未加载","Upload a dataset in Detection Studio":"请在检测实验室上传数据集",
# "Intelligence workspace":"智能工作区","Navigate through the research and analysis modules.":"浏览研究与分析模块。",
# "Detection Studio":"检测实验室","Dataset Explorer":"数据集浏览器","Model Intelligence":"模型智能分析",
# "Live Interaction":"实时交互","READY":"就绪","PLANNED":"计划中","Model configuration":"模型配置",
# "Active research model.":"当前研究模型。","ACTIVE MODEL":"当前模型","FEATURE DIMENSIONS":"特征维度",
# "Expected input columns":"预期输入列","Understand Interaction.<br>Support Better Learning.":"理解交互。<br>助力更好的学习。",
# "An intelligent research platform that analyses interaction behaviour using machine learning to identify signals associated with confusion in the DUX dataset.":"一个利用机器学习分析交互行为、识别 DUX 数据集中与困惑相关信号的智能研究平台。",
# "Execute trained XGBoost models on processed 5-second DUX windows and inspect prediction probabilities.":"在处理后的 DUX 五秒窗口数据上运行已训练的 XGBoost 模型并检查预测概率。",
# "Load a valid model before running detection.":"运行检测前请加载有效模型。","Input data":"输入数据",
# "Upload a processed dataset containing the exact 77 model features.":"上传包含模型所需全部 77 个特征的处理后数据集。",
# "Select processed DUX windows":"选择处理后的 DUX 窗口","All model input features are available.":"模型所需输入特征均已具备。",
# "▶  EXECUTE DETECTION":"▶ 执行检测","Running XGBoost inference...":"正在运行 XGBoost 推理...",
# "Inference completed.":"推理已完成。","Detection results":"检测结果","Total Windows":"窗口总数",
# "Confusion Signals":"困惑信号","No Signal":"无信号","Mean Probability":"平均概率",
# "Prediction Distribution":"预测分布","Prediction Probability Distribution":"预测概率分布",
# "Prediction table":"预测表格","⬇ Download prediction results":"⬇ 下载预测结果",
# "Explore processed behavioural windows, inspect features, and understand the structure of the DUX dataset.":"探索处理后的行为窗口、检查特征并了解 DUX 数据集结构。",
# "Upload a DUX dataset for exploration":"上传 DUX 数据集进行探索","Dataset profile":"数据集概况",
# "Rows":"行数","Columns":"列数","Missing Values":"缺失值","Numeric Features":"数值特征",
# "Missing Values by Feature":"各特征缺失值","Top Features by Variance":"方差最高的特征",
# "Feature inspection":"特征检查","Choose a numerical feature":"选择一个数值特征","Dataset preview":"数据集预览",
# "Inspect the trained XGBoost model, feature schema, decision threshold and training metadata.":"检查已训练的 XGBoost 模型、特征结构、决策阈值和训练元数据。",
# "Model specification":"模型规格","Algorithm":"算法","Feature Count":"特征数量","Window Duration":"窗口时长",
# "Model metadata":"模型元数据","Target definition":"目标定义","Target column":"目标列","Window duration":"窗口时长",
# "Model file":"模型文件","Model File Size":"模型文件大小","Model file exists.":"模型文件存在。",
# "Feature schema":"特征结构","The exact feature names expected by the trained pipeline.":"训练流程所需的准确特征名称。",
# "Feature Index":"特征序号","Feature Name":"特征名称","⬇ Download model feature schema":"⬇ 下载模型特征结构",
# "A future real-time behavioural analysis environment for consent-based interaction monitoring.":"未来的实时行为分析环境，基于用户同意进行交互监测。",
# "COLLECTOR NOT CONNECTED":"采集器未连接","Live monitoring architecture":"实时监测架构",
# "The planned pipeline for real-time model inference.":"实时模型推理的计划流程。",
# "User Consent":"用户同意","Event Collection":"事件采集","5-Second Windows":"五秒窗口",
# "Feature Engineering":"特征工程","Model Inference":"模型推理","Adaptive Support":"自适应支持",
# "Privacy and user control":"隐私与用户控制",
# "The collector must never record typed text, actual key values, passwords or form contents.":"采集器不得记录输入文本、实际按键值、密码或表单内容。",
# "Real-time monitoring is not active. No interaction is currently being collected.":"实时监测尚未启用，目前不会收集任何交互数据。",
# "DUX-AWARE INTELLIGENCE PLATFORM · RESEARCH PROTOTYPE":"DUX-AWARE 智能平台 · 研究原型",
# "Machine Learning-Based Behavioural Signal Analysis":"基于机器学习的行为信号分析",
# "Not specified":"未指定","Not loaded":"尚未加载",
# "Live session control":"实时会话控制",
# "I understand and consent to collecting pointer events and keyboard timing in the interaction area. No typed content or actual key values will be stored.":"我理解并同意在交互区域收集指针事件和键盘时间信息。系统不会保存输入文本或实际按键值。",
# "▶ Start live session":"▶ 开始实时会话",
# "■ Stop session":"■ 停止会话",
# "Reset session data":"重置会话数据",
# "Live interaction intelligence":"实时交互智能",
# "Session duration":"会话时长",
# "Captured events":"已捕获事件",
# "Movement events":"移动事件",
# "Click events":"点击事件",
# "Neural Interaction Trace":"神经交互轨迹",
# "The trace is reconstructed from real pointer events captured inside the consented canvas. Purple points represent clicks; the green point is the latest cursor position.":"轨迹根据授权交互区域内捕获的真实指针事件重建。紫色点表示点击，绿色点表示最新光标位置。",
# "Mouse trajectory":"鼠标轨迹",
# "Current cursor":"当前光标",
# "Normalised vertical position":"标准化垂直位置",
# "Normalised horizontal position":"标准化水平位置",
# "Five-second Interaction Windows":"五秒交互窗口",
# "Event count":"事件数量",
# "Click count":"点击数量",
# "Events":"事件",
# "Clicks":"点击",
# "Start a session, then move and click inside the canvas to create your live interaction trace.":"开始会话后，在画布内移动鼠标并点击，即可生成实时交互轨迹。",
# "Five-second windows will appear as events are collected.":"收集事件时将显示五秒窗口。",
# "Model inference readiness":"模型推理准备状态",
# "The selected trained model is unavailable. Live inference cannot run until the model bundle is loaded.":"所选训练模型不可用。加载模型包后才能运行实时推理。",
# "Required model features":"所需模型特征",
# "Research integrity: the browser collector currently produces event-level traces and descriptive five-second summaries. It does not yet reproduce the audited 77-feature DUX feature-engineering pipeline. Therefore, live XGBoost predictions are intentionally disabled rather than feeding guessed or fabricated feature values into the trained model.":"研究完整性说明：当前浏览器采集器可生成事件轨迹和描述性五秒摘要，但尚未复现经过审计的 77 项 DUX 特征工程流程。因此，系统暂时禁用实时 XGBoost 预测，避免向模型输入猜测或伪造的特征值。",
# "Offline inference on validated 77-feature DUX windows remains available in Detection Studio. The live engine must be connected to the exact audited feature builder before predictions can be enabled.":"检测实验室仍可对经过验证的 77 特征 DUX 窗口执行离线推理。只有连接完全一致且经过审计的特征构建器后，才能启用实时预测。",
# "⬇ Download captured event data (CSV)":"⬇ 下载捕获的事件数据 (CSV)",
# "⬇ Download five-second interaction summary (CSV)":"⬇ 下载五秒交互摘要 (CSV)",
# "Live capture is active. This page refreshes as interaction batches arrive. Use Stop session to end collection.":"实时采集已启动。收到事件批次时页面会刷新。使用停止会话结束采集。"
# }
# }

# def _translate_value(value):
#     if isinstance(value, str):
#         table = UI_TRANSLATIONS.get(st.session_state.get("dux_language", "en"), {})
#         # Longest phrases first prevents partial phrase collisions.
#         for source in sorted(table, key=len, reverse=True):
#             value = value.replace(source, table[source])
#         return value
#     if isinstance(value, tuple):
#         return tuple(_translate_value(v) for v in value)
#     if isinstance(value, list):
#         return [_translate_value(v) for v in value]
#     if isinstance(value, dict):
#         return {_translate_value(k): _translate_value(v) for k, v in value.items()}
#     return value

# def tr(value):
#     return _translate_value(value)



# # 2. ADVANCED VISUAL THEME


# st.markdown("""
# <style>
# @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

# :root {
#     --bg: #0B1120;
#     --surface: #111C2E;
#     --surface2: #17253A;
#     --border: #26364D;
#     --text: #E8F0FA;
#     --muted: #8EA3BB;
#     --cyan: #43D9CE;
#     --blue: #789BFF;
# }

# html, body, [class*="css"] {
#     font-family: 'Inter', sans-serif;
# }

# .stApp {
#     background:
#         radial-gradient(ellipse at 85% 0%, #172B43 0%, transparent 35%),
#         linear-gradient(135deg, #0B1120 0%, #0D1524 100%);
#     color: var(--text);
# }

# header[data-testid="stHeader"] {
#     background: rgba(11,17,32,0.85);
# }

# .block-container {
#     padding-top: 2rem;
#     padding-bottom: 3rem;
#     max-width: 1500px;
# }

# section[data-testid="stSidebar"] {
#     background: #0D1728;
#     border-right: 1px solid #26364D;
# }

# section[data-testid="stSidebar"] > div {
#     padding-top: 1.5rem;
# }

# h1, h2, h3 {
#     color: #E8F0FA !important;
#     letter-spacing: -0.6px;
# }

# p, label {
#     color: #AFC0D3;
# }

# div[data-testid="stMetric"] {
#     background: #111C2E;
#     border: 1px solid #26364D;
#     border-radius: 14px;
#     padding: 18px 20px;
# }

# div[data-testid="stMetricLabel"] {
#     color: #8EA3BB;
# }

# div[data-testid="stMetricValue"] {
#     color: #E8F0FA;
#     font-weight: 700;
# }

# div[data-testid="stFileUploader"] {
#     background: #111C2E;
#     border: 1px dashed #435D7C;
#     border-radius: 14px;
#     padding: 12px;
# }

# .stButton > button {
#     background: linear-gradient(100deg, #20B9B0, #398FCE);
#     color: #061522;
#     border: none;
#     border-radius: 10px;
#     padding: 0.65rem 1.3rem;
#     font-weight: 700;
#     transition: 0.2s;
# }

# .stButton > button:hover {
#     background: linear-gradient(100deg, #43D9CE, #789BFF);
#     color: #061522;
#     border: none;
#     transform: translateY(-1px);
# }

# div[data-baseweb="select"] > div {
#     background: #17253A;
#     border-color: #354A65;
#     border-radius: 9px;
# }

# hr {
#     border-color: #26364D;
# }

# div[data-testid="stDataFrame"] {
#     border: 1px solid #26364D;
#     border-radius: 12px;
# }

# div[data-testid="stAlert"] {
#     border-radius: 12px;
# }

# .dux-brand {
#     font-size: 24px;
#     font-weight: 800;
#     color: #F0F6FF;
#     letter-spacing: -1px;
# }

# .dux-subbrand {
#     font-size: 10px;
#     color: #43D9CE;
#     letter-spacing: 2px;
#     font-weight: 700;
# }

# .dux-hero {
#     background: linear-gradient(115deg, #142B42, #18243A 60%, #20294A);
#     border: 1px solid #30445E;
#     border-radius: 20px;
#     padding: 30px;
#     margin-bottom: 22px;
# }

# .dux-hero-title {
#     font-size: 34px;
#     font-weight: 800;
#     color: #F1F6FF;
#     letter-spacing: -1.3px;
# }

# .dux-hero-description {
#     font-size: 14px;
#     line-height: 1.8;
#     color: #B4C6D9;
#     max-width: 760px;
# }

# .dux-eyebrow {
#     color: #43D9CE;
#     font-size: 11px;
#     letter-spacing: 2px;
#     font-weight: 800;
#     margin-bottom: 12px;
# }

# .dux-card {
#     background: linear-gradient(145deg, #142238, #111C2E);
#     border: 1px solid #2A3D56;
#     border-radius: 16px;
#     padding: 20px;
#     min-height: 135px;
# }

# .dux-card-label {
#     color: #91A7C0;
#     font-size: 12px;
#     font-weight: 600;
# }

# .dux-card-value {
#     color: #F0F6FF;
#     font-size: 29px;
#     font-weight: 800;
#     margin-top: 12px;
# }

# .dux-card-foot {
#     color: #43D9CE;
#     font-size: 11px;
#     margin-top: 5px;
# }

# .dux-section-label {
#     color: #43D9CE;
#     font-size: 11px;
#     letter-spacing: 1.8px;
#     font-weight: 800;
# }

# .dux-status {
#     display: inline-block;
#     background: #123B36;
#     color: #55E2B2;
#     border: 1px solid #246A5D;
#     padding: 6px 12px;
#     border-radius: 20px;
#     font-size: 11px;
#     font-weight: 700;
# }

# .dux-status-muted {
#     display: inline-block;
#     background: #263449;
#     color: #A9BED4;
#     border: 1px solid #405570;
#     padding: 6px 12px;
#     border-radius: 20px;
#     font-size: 11px;
#     font-weight: 700;
# }

# .dux-sidebar-footer {
#     color: #71869F;
#     font-size: 10px;
#     line-height: 1.7;
#     margin-top: 25px;
# }
# </style>
# """, unsafe_allow_html=True)


# # 3. MODEL LOADING


# @st.cache_resource
# def load_model(path):
#     return joblib.load(path)


# def get_model(name):
#     path = MODEL_PATHS[name]

#     if not path.exists():
#         raise FileNotFoundError(f"Model not found: {path}")

#     return load_model(str(path))



# # 4. DATASET FUNCTIONS


# @st.cache_data
# def read_dataset(file_bytes, filename):
#     ext = Path(filename).suffix.lower()

#     if ext in [".tsv", ".txt"]:
#         return pd.read_csv(io.BytesIO(file_bytes), sep="\t")

#     return pd.read_csv(io.BytesIO(file_bytes))


# def run_inference(bundle, dataframe):
#     features = bundle.get("feature_columns")

#     if not features:
#         raise ValueError("Model bundle has no feature_columns.")

#     missing = [c for c in features if c not in dataframe.columns]

#     if missing:
#         raise ValueError(
#             f"Missing {len(missing)} model features: "
#             + ", ".join(missing[:12])
#         )

#     X = dataframe[features].copy()

#     for col in features:
#         X[col] = pd.to_numeric(X[col], errors="coerce")

#     all_missing = X.columns[X.isna().all()].tolist()

#     if all_missing:
#         raise ValueError(
#             "Features contain no usable numeric values: "
#             + ", ".join(all_missing[:12])
#         )

#     probabilities = bundle["pipeline"].predict_proba(X)[:, 1]

#     threshold = float(bundle.get("threshold", 0.5))

#     results = dataframe.copy()
#     results["Confusion_Probability"] = probabilities
#     results["Predicted_Confusion"] = (
#         probabilities >= threshold
#     ).astype(int)

#     results["Prediction_Label"] = np.where(
#         results["Predicted_Confusion"] == 1,
#         "Confusion Signal",
#         "No Confusion Signal"
#     )

#     return results, threshold



# # 5. REUSABLE UI COMPONENTS


# def hero(title, description, eyebrow="DUX-AWARE INTELLIGENCE"):
#     st.markdown(
#         f"""
#         <div class="dux-hero">
#             <div class="dux-eyebrow">{eyebrow}</div>
#             <div class="dux-hero-title">{title}</div>
#             <div class="dux-hero-description">{description}</div>
#         </div>
#         """,
#         unsafe_allow_html=True
#     )


# def metric_card(label, value, foot, icon=""):
#     st.markdown(
#         f"""
#         <div class="dux-card">
#             <div class="dux-card-label">{icon} &nbsp; {label}</div>
#             <div class="dux-card-value">{value}</div>
#             <div class="dux-card-foot">{foot}</div>
#         </div>
#         """,
#         unsafe_allow_html=True
#     )


# def section_title(title, subtitle=None):
#     st.markdown(
#         f'<div class="dux-section-label">{title.upper()}</div>',
#         unsafe_allow_html=True
#     )
#     st.markdown(f"### {title}")

#     if subtitle:
#         st.caption(subtitle)


# def plotly_theme(fig, height=340):
#     fig.update_layout(
#         template="plotly_dark",
#         paper_bgcolor="rgba(0,0,0,0)",
#         plot_bgcolor="rgba(0,0,0,0)",
#         font=dict(family="Inter", color="#AFC0D3"),
#         height=height,
#         margin=dict(l=15, r=15, t=45, b=15),
#         legend=dict(
#             bgcolor="rgba(0,0,0,0)",
#             borderwidth=0
#         )
#     )
#     return fig



# # 6. SIDEBAR NAVIGATION


# with st.sidebar:

#     language_label = st.selectbox(
#         "Interface language",
#         list(LANGUAGES.keys()),
#         index=0,
#         key="dux_language_selector",
#         label_visibility="visible"
#     )
#     st.session_state["dux_language"] = LANGUAGES[language_label]

#     # Translate all subsequent Streamlit text arguments without changing
#     # internal page/model identifiers or data column names.
#     if not st.session_state.get("_dux_i18n_patched", False):
#         _dux_originals = {}
#         for _name in (
#             "markdown", "title", "header", "subheader", "caption", "write",
#             "text", "info", "success", "warning", "error", "exception",
#             "radio", "selectbox", "multiselect", "file_uploader", "button",
#             "download_button", "spinner", "metric", "text_input"
#         ):
#             if hasattr(st, _name):
#                 _dux_originals[_name] = getattr(st, _name)
#         def _make_translated(original, api_name):
#             def _wrapped(*args, **kwargs):
#                 args = list(args)
#                 kwargs = dict(kwargs)
#                 # Keep stable internal option values unchanged; format_func
#                 # localises only what the user sees.
#                 if api_name in ("radio", "selectbox", "multiselect"):
#                     if args:
#                         args[0] = _translate_value(args[0])  # visible label
#                     if len(args) > 1:
#                         # options are internal keys used by page/model logic
#                         pass
#                     for key in ("label", "placeholder", "help"):
#                         if key in kwargs:
#                             kwargs[key] = _translate_value(kwargs[key])
#                 else:
#                     args = [_translate_value(v) for v in args]
#                     kwargs = {k: _translate_value(v) for k, v in kwargs.items()}
#                 return original(*args, **kwargs)
#             return _wrapped
#         for _name, _original in _dux_originals.items():
#             setattr(st, _name, _make_translated(_original, _name))
#         st.session_state["_dux_i18n_patched"] = True

#     # Direction and typography follow the selected language across the app.
#     _rtl = st.session_state["dux_language"] == "ar"
#     st.markdown(
#         f"<style>"
#         f".stApp, [data-testid='stAppViewContainer'] {{direction:{'rtl' if _rtl else 'ltr'};}}"
#         f"section[data-testid='stSidebar'] {{direction:{'rtl' if _rtl else 'ltr'};}}"
#         f".stMarkdown, .stText, label, p, h1, h2, h3 {{text-align:{'right' if _rtl else 'left'};}}"
#         f"div[data-testid='stMetric'] {{direction:{'rtl' if _rtl else 'ltr'};}}"
#         f"</style>",
#         unsafe_allow_html=True
#     )

#     st.markdown(
#         """
#         <div style="padding:5px 0 22px 0">
#             <div style="font-size:30px">🧠</div>
#             <div class="dux-brand">DUX-AWARE</div>
#             <div class="dux-subbrand">INTELLIGENCE PLATFORM</div>
#         </div>
#         """,
#         unsafe_allow_html=True
#     )

#     st.markdown("---")

#     page = st.radio(
#         "WORKSPACE",
#         [
#             "Overview",
#             "Detection Studio",
#             "Dataset Explorer",
#             "Model Intelligence",
#             "Live Interaction"
#         ],
#         format_func=tr,
#         label_visibility="visible"
#     )

#     st.markdown("---")

#     st.markdown("**MODEL CONFIGURATION**")

#     selected_model = st.selectbox(
#         "Active detection model",
#         list(MODEL_PATHS.keys()),
#         format_func=tr
#     )

#     st.markdown("---")

#     st.markdown(
#         """
#         <div class="dux-sidebar-footer">
#             RESEARCH ENVIRONMENT<br>
#             DUX DATASET · XGBOOST<br>
#             77 ENGINEERED FEATURES<br><br>
#             Privacy-first research prototype.<br>
#             Not a clinical diagnostic system.
#         </div>
#         """,
#         unsafe_allow_html=True
#     )


# # 7. LOAD ACTIVE MODEL


# bundle = None
# model_error = None

# try:
#     bundle = get_model(selected_model)
# except Exception as exc:
#     model_error = str(exc)

# if bundle is not None:
#     features = bundle.get("feature_columns", [])
#     threshold = float(bundle.get("threshold", 0.5))
# else:
#     features = []
#     threshold = None


# # 8. GLOBAL HEADER


# left, right = st.columns([3, 1])

# with left:
#     st.markdown(
#         '<div class="dux-section-label">HUMAN INTERACTION ANALYTICS</div>',
#         unsafe_allow_html=True
#     )

# with right:
#     if bundle is not None:
#         st.markdown(
#             '<div style="text-align:right"><span class="dux-status">'
#             '● MODEL CONNECTED</span></div>',
#             unsafe_allow_html=True
#         )
#     else:
#         st.markdown(
#             '<div style="text-align:right"><span class="dux-status-muted">'
#             'MODEL UNAVAILABLE</span></div>',
#             unsafe_allow_html=True
#         )

# if model_error:
#     st.error(f"Model loading error: {model_error}")


# # 9. OVERVIEW


# if page == "Overview":

#     hero(
#         "Understand Interaction.<br>Support Better Learning.",
#         "An intelligent research platform that analyses interaction "
#         "behaviour using machine learning to identify signals associated "
#         "with confusion in the DUX dataset."
#     )

#     st.markdown("")

#     section_title(
#         "Platform at a glance",
#         "Current model integration and research environment."
#     )

#     c1, c2, c3, c4 = st.columns(4)

#     with c1:
#         metric_card(
#             "Engineered Features",
#             str(len(features)) if bundle else "—",
#             "Model input dimensions",
#             "◈"
#         )

#     with c2:
#         metric_card(
#             "Integrated Models",
#             "02",
#             "Trained XGBoost bundles",
#             "◎"
#         )

#     with c3:
#         metric_card(
#             "Decision Threshold",
#             f"{threshold:.4f}" if threshold is not None else "—",
#             selected_model,
#             "⌁"
#         )

#     with c4:
#         metric_card(
#             "Dataset Status",
#             "Not loaded",
#             "Upload a dataset in Detection Studio",
#             "▦"
#         )

#     st.markdown("")

#     left, right = st.columns([1.35, 1])

#     with left:
#         section_title(
#             "Intelligence workspace",
#             "Navigate through the research and analysis modules."
#         )

#         modules = [
#             ("01", "Detection Studio", "Run trained models on processed DUX windows.", "READY"),
#             ("02", "Dataset Explorer", "Inspect behavioural windows and data structure.", "READY"),
#             ("03", "Model Intelligence", "Review model architecture and parameters.", "READY"),
#             ("04", "Live Interaction", "Future real-time interaction collection.", "PLANNED")
#         ]

#         for number, name, desc, status in modules:
#             with st.container(border=True):
#                 a, b, c = st.columns([0.5, 3, 1])

#                 a.markdown(f"**{number}**")
#                 b.markdown(f"**{name}**")
#                 b.caption(desc)

#                 if status == "READY":
#                     c.markdown(
#                         '<span class="dux-status">READY</span>',
#                         unsafe_allow_html=True
#                     )
#                 else:
#                     c.markdown(
#                         '<span class="dux-status-muted">PLANNED</span>',
#                         unsafe_allow_html=True
#                     )

#     with right:
#         section_title(
#             "Model configuration",
#             "Active research model."
#         )

#         if bundle:
#             st.markdown(
#                 f"""
#                 <div class="dux-card">
#                     <div class="dux-card-label">ACTIVE MODEL</div>
#                     <div style="font-size:22px;font-weight:800;color:#F0F6FF;margin-top:12px">
#                         {selected_model}
#                     </div>
#                     <div style="color:#43D9CE;margin-top:12px;font-size:13px">
#                         ● Successfully loaded
#                     </div>
#                     <hr style="border-color:#26364D">
#                     <div class="dux-card-label">FEATURE DIMENSIONS</div>
#                     <div class="dux-card-value">{len(features)}</div>
#                     <div class="dux-card-foot">Expected input columns</div>
#                     <div class="dux-card-label" style="margin-top:18px">
#                         DECISION THRESHOLD
#                     </div>
#                     <div class="dux-card-value">{threshold:.4f}</div>
#                 </div>
#                 """,
#                 unsafe_allow_html=True
#             )
#         else:
#             st.error("The active model could not be loaded.")

#     st.markdown("")
#     st.info(
#         "Research note: DUX-Aware identifies signals associated with "
#         "the dataset's operational confusion labels. Predictions are "
#         "not psychological or clinical diagnoses."
#     )


# # 10. DETECTION STUDIO


# elif page == "Detection Studio":

#     hero(
#         "Detection Studio",
#         "Execute trained XGBoost models on processed 5-second DUX "
#         "windows and inspect prediction probabilities."
#     )

#     if bundle is None:
#         st.error("Load a valid model before running detection.")
#         st.stop()

#     st.markdown("")

#     c1, c2, c3 = st.columns(3)

#     c1.metric("Active Model", selected_model)
#     c2.metric("Input Features", len(features))
#     c3.metric("Decision Threshold", f"{threshold:.4f}")

#     section_title(
#         "Input data",
#         "Upload a processed dataset containing the exact 77 model features."
#     )

#     uploaded = st.file_uploader(
#         "Select processed DUX windows",
#         type=["csv", "tsv", "txt"],
#         key="detection_upload"
#     )

#     if uploaded is not None:

#         try:
#             df = read_dataset(
#                 uploaded.getvalue(),
#                 uploaded.name
#             )

#             st.session_state["dux_uploaded_df"] = df
#             st.session_state["dux_uploaded_name"] = uploaded.name

#             st.success(
#                 f"Dataset loaded: {len(df):,} rows × {len(df.columns)} columns"
#             )

#             missing = [f for f in features if f not in df.columns]

#             if missing:
#                 st.error(
#                     f"Dataset is missing {len(missing)} required features."
#                 )
#                 st.code("\n".join(missing[:30]))
#             else:
#                 st.success("All model input features are available.")

#                 if st.button(
#                     "▶  EXECUTE DETECTION",
#                     type="primary",
#                     use_container_width=True
#                 ):

#                     with st.spinner("Running XGBoost inference..."):
#                         result, used_threshold = run_inference(
#                             bundle,
#                             df
#                         )

#                     st.session_state["dux_results"] = result
#                     st.session_state["dux_threshold"] = used_threshold
#                     st.session_state["dux_result_model"] = selected_model

#                     st.success("Inference completed.")

#         except Exception as exc:
#             st.error("Could not read the uploaded dataset.")
#             st.exception(exc)

#     if "dux_results" in st.session_state:

#         results = st.session_state["dux_results"]

#         if st.session_state.get("dux_result_model") != selected_model:
#             st.warning(
#                 "These results were generated by a different model. "
#                 "Run detection again to use the currently selected model."
#             )

#         else:
#             st.markdown("---")

#             section_title(
#                 "Detection results",
#                 "Predictions generated by the selected trained model."
#             )

#             total = len(results)
#             positives = int(results["Predicted_Confusion"].sum())
#             negatives = total - positives
#             mean_probability = results["Confusion_Probability"].mean()

#             a, b, c, d = st.columns(4)

#             a.metric("Total Windows", f"{total:,}")
#             b.metric("Confusion Signals", f"{positives:,}")
#             c.metric("No Signal", f"{negatives:,}")
#             d.metric("Mean Probability", f"{mean_probability:.3f}")

#             left, right = st.columns(2)

#             with left:
#                 fig = px.pie(
#                     names=["Confusion Signal", "No Confusion Signal"],
#                     values=[positives, negatives],
#                     hole=0.65,
#                     title=tr("Prediction Distribution"),
#                     color_discrete_sequence=["#FF7185", "#43D9CE"]
#                 )
#                 fig.update_traces(
#                     textposition="inside",
#                     textinfo="percent+label"
#                 )
#                 st.plotly_chart(
#                     plotly_theme(fig),
#                     use_container_width=True
#                 )

#             with right:
#                 fig = px.histogram(
#                     results,
#                     x="Confusion_Probability",
#                     nbins=35,
#                     title=tr("Prediction Probability Distribution"),
#                     color_discrete_sequence=["#789BFF"]
#                 )

#                 fig.add_vline(
#                     x=threshold,
#                     line_dash="dash",
#                     line_color="#FFB86B",
#                     annotation_text="Decision threshold"
#                 )

#                 st.plotly_chart(
#                     plotly_theme(fig),
#                     use_container_width=True
#                 )

#             section_title("Prediction table")

#             st.dataframe(
#                 results,
#                 use_container_width=True,
#                 height=400
#             )

#             csv = results.to_csv(index=False).encode("utf-8")

#             st.download_button(
#                 "⬇ Download prediction results",
#                 data=csv,
#                 file_name="DUX_Aware_Predictions.csv",
#                 mime="text/csv"
#             )


# # 11. DATASET EXPLORER


# elif page == "Dataset Explorer":

#     hero(
#         "Dataset Explorer",
#         "Explore processed behavioural windows, inspect features, "
#         "and understand the structure of the DUX dataset."
#     )

#     uploaded = st.file_uploader(
#         "Upload a DUX dataset for exploration",
#         type=["csv", "tsv", "txt"],
#         key="explorer_upload"
#     )

#     if uploaded is not None:

#         try:
#             df = read_dataset(
#                 uploaded.getvalue(),
#                 uploaded.name
#             )

#             st.session_state["dux_explorer_df"] = df

#             section_title("Dataset profile")

#             a, b, c, d = st.columns(4)

#             a.metric("Rows", f"{len(df):,}")
#             b.metric("Columns", f"{len(df.columns):,}")
#             c.metric("Missing Values", f"{df.isna().sum().sum():,}")
#             d.metric(
#                 "Numeric Features",
#                 str(len(df.select_dtypes(include=np.number).columns))
#             )

#             left, right = st.columns(2)

#             with left:
#                 missing = (
#                     df.isna().sum()
#                     .sort_values(ascending=False)
#                     .head(15)
#                 )

#                 missing_df = missing.reset_index()
#                 missing_df.columns = ["Feature", "Missing Values"]

#                 fig = px.bar(
#                     missing_df,
#                     x="Missing Values",
#                     y="Feature",
#                     orientation="h",
#                     title=tr("Missing Values by Feature"),
#                     color="Missing Values",
#                     color_continuous_scale="Teal"
#                 )

#                 st.plotly_chart(
#                     plotly_theme(fig),
#                     use_container_width=True
#                 )

#             with right:
#                 numeric = df.select_dtypes(include=np.number)

#                 if not numeric.empty:
#                     variance = (
#                         numeric.var()
#                         .sort_values(ascending=False)
#                         .head(15)
#                         .reset_index()
#                     )
#                     variance.columns = ["Feature", "Variance"]

#                     fig = px.bar(
#                         variance,
#                         x="Variance",
#                         y="Feature",
#                         orientation="h",
#                         title=tr("Top Features by Variance"),
#                         color="Variance",
#                         color_continuous_scale="Blues"
#                     )

#                     st.plotly_chart(
#                         plotly_theme(fig),
#                         use_container_width=True
#                     )

#             section_title("Feature inspection")

#             numeric_columns = list(
#                 df.select_dtypes(include=np.number).columns
#             )

#             if numeric_columns:

#                 chosen = st.selectbox(
#                     "Choose a numerical feature",
#                     numeric_columns
#                 )

#                 fig = px.histogram(
#                     df,
#                     x=chosen,
#                     nbins=40,
#                     title=tr("Distribution: ") + chosen,
#                     color_discrete_sequence=["#43D9CE"]
#                 )

#                 st.plotly_chart(
#                     plotly_theme(fig),
#                     use_container_width=True
#                 )

#             st.subheader("Dataset preview")

#             st.dataframe(
#                 df.head(100),
#                 use_container_width=True,
#                 height=400
#             )

#         except Exception as exc:
#             st.error("Dataset exploration failed.")
#             st.exception(exc)

#     else:
#         st.info(
#             "Upload a processed dataset to inspect its structure. "
#             "No sample data is generated automatically."
#         )


# # 12. MODEL INTELLIGENCE


# elif page == "Model Intelligence":

#     hero(
#         "Model Intelligence",
#         "Inspect the trained XGBoost model, feature schema, "
#         "decision threshold and training metadata."
#     )

#     if bundle is None:
#         st.error("The selected model is unavailable.")
#         st.stop()

#     section_title("Model specification")

#     a, b, c = st.columns(3)

#     a.metric("Algorithm", "XGBoost")
#     b.metric("Feature Count", len(features))
#     c.metric("Window Duration", f"{bundle.get('window_seconds', '—')} sec")

#     st.markdown("")

#     left, right = st.columns(2)

#     with left:
#         st.markdown("#### Model metadata")

#         metadata = {
#             "Target definition": bundle.get("target_definition", "Not specified"),
#             "Target column": bundle.get("target_column", "Not specified"),
#             "Decision threshold": threshold,
#             "Window duration": bundle.get("window_seconds", "Not specified"),
#         }

#         st.json(metadata)

#     with right:
#         st.markdown("#### Model file")

#         path = MODEL_PATHS[selected_model]

#         st.code(str(path), language="text")

#         if path.exists():
#             size_mb = path.stat().st_size / (1024 * 1024)
#             st.metric("Model File Size", f"{size_mb:.2f} MB")
#             st.success("Model file exists.")

#     st.markdown("---")

#     section_title(
#         "Feature schema",
#         "The exact feature names expected by the trained pipeline."
#     )

#     feature_df = pd.DataFrame({
#         "Feature Index": range(1, len(features) + 1),
#         "Feature Name": features
#     })

#     st.dataframe(
#         feature_df,
#         use_container_width=True,
#         height=450
#     )

#     st.download_button(
#         "⬇ Download model feature schema",
#         data=feature_df.to_csv(index=False).encode("utf-8"),
#         file_name="DUX_Model_Feature_Schema.csv",
#         mime="text/csv"
#     )

#     st.info(
#         "Explainable AI and SHAP-based feature attribution will be "
#         "integrated after validating the inference data and background "
#         "samples against the exact model pipeline."
#     )


# # 13. LIVE INTERACTION


# elif page == "Live Interaction":

#     hero(
#         tr("Live Interaction"),
#         tr("A consent-based live interaction workspace. Capture cursor movement and interaction timing inside the research area, build five-second windows, and inspect the live behavioural trace.")
#     )

#     st.markdown(
#         """
#         <div class="dux-card" style="border-left:4px solid #43D9CE">
#         <b>Privacy-first collection</b><br>
#         This module captures pointer movement/click coordinates only inside the
#         interaction canvas below. It records keyboard event timing only while
#         the canvas is focused; it never stores key identities, typed text,
#         passwords, or form contents. It does not monitor other applications
#         or the entire desktop.
#         </div>
#         """,
#         unsafe_allow_html=True
#     )

#     if "dux_live_consent" not in st.session_state:
#         st.session_state["dux_live_consent"] = False
#     if "dux_live_active" not in st.session_state:
#         st.session_state["dux_live_active"] = False
#     if "dux_live_events" not in st.session_state:
#         st.session_state["dux_live_events"] = []
#     if "dux_live_last_seq" not in st.session_state:
#         st.session_state["dux_live_last_seq"] = 0
#     if "dux_live_started_at" not in st.session_state:
#         st.session_state["dux_live_started_at"] = None

#     st.subheader(tr("Live session control"))
#     consent = st.checkbox(
#         tr("I understand and consent to collecting pointer events and keyboard timing in the interaction area. No typed content or actual key values will be stored."),
#         value=st.session_state["dux_live_consent"],
#         key="dux_live_consent_checkbox"
#     )
#     st.session_state["dux_live_consent"] = consent

#     c1, c2, c3 = st.columns([1, 1, 2])
#     with c1:
#         start_clicked = st.button(
#             tr("▶ Start live session"),
#             type="primary",
#             disabled=(not consent or st.session_state["dux_live_active"]),
#             use_container_width=True
#         )
#     with c2:
#         stop_clicked = st.button(
#             tr("■ Stop session"),
#             disabled=(not st.session_state["dux_live_active"]),
#             use_container_width=True
#         )
#     with c3:
#         if st.button(tr("Reset session data"), disabled=st.session_state["dux_live_active"], use_container_width=True):
#             st.session_state["dux_live_events"] = []
#             st.session_state["dux_live_last_seq"] = 0
#             st.session_state["dux_live_started_at"] = None
#             st.rerun()

#     if start_clicked:
#         st.session_state["dux_live_events"] = []
#         st.session_state["dux_live_last_seq"] = 0
#         st.session_state["dux_live_started_at"] = time.time()
#         st.session_state["dux_live_active"] = True
#         st.rerun()

#     if stop_clicked:
#         st.session_state["dux_live_active"] = False
#         st.rerun()

#     active = st.session_state["dux_live_active"]
#     component_value = dux_live_component(active=active, lang=st.session_state.get("dux_language", "en"), key="dux_live_canvas")

#     if isinstance(component_value, dict):
#         seq = int(component_value.get("seq", 0))
#         if seq > st.session_state["dux_live_last_seq"]:
#             incoming = component_value.get("events", [])
#             if isinstance(incoming, list):
#                 st.session_state["dux_live_events"].extend(incoming)
#                 st.session_state["dux_live_events"] = st.session_state["dux_live_events"][-12000:]
#             st.session_state["dux_live_last_seq"] = seq

#     events = st.session_state["dux_live_events"]
#     event_df = pd.DataFrame(events)

#     # Convert relative event timestamps into five-second research windows.
#     if not event_df.empty and "t" in event_df:
#         event_df["t"] = pd.to_numeric(event_df["t"], errors="coerce")
#         event_df["window_id"] = (event_df["t"].fillna(0) // 5000).astype(int)
#         window_rows = []
#         for wid, g in event_df.groupby("window_id", sort=True):
#             moves = g[g["type"] == "move"].copy()
#             clicks = int((g["type"] == "click").sum())
#             key_downs = int((g["type"] == "key_down").sum())
#             key_ups = int((g["type"] == "key_up").sum())
#             if len(moves) > 1:
#                 xy = moves[["x", "y"]].apply(pd.to_numeric, errors="coerce").dropna()
#                 if len(xy) > 1:
#                     dx = xy["x"].diff()
#                     dy = xy["y"].diff()
#                     dist = np.sqrt(dx.pow(2) + dy.pow(2)).dropna()
#                     direction = np.arctan2(dy, dx)
#                     turns = direction.diff().abs()
#                     direction_shifts = int((turns > 0.65).sum())
#                     path_length = float(dist.sum())
#                     mean_step = float(dist.mean()) if len(dist) else 0.0
#                 else:
#                     direction_shifts, path_length, mean_step = 0, 0.0, 0.0
#             else:
#                 direction_shifts, path_length, mean_step = 0, 0.0, 0.0
#             window_rows.append({
#                 "window_id": int(wid),
#                 "window_label": f"{int(wid)*5:02d}–{int(wid)*5+5:02d}s",
#                 "events": int(len(g)),
#                 "movement_events": int((g["type"] == "move").sum()),
#                 "click_events": clicks,
#                 "key_down_timing_events": key_downs,
#                 "key_up_timing_events": key_ups,
#                 "direction_change_estimate": direction_shifts,
#                 "normalised_path_length": path_length,
#                 "mean_normalised_step": mean_step
#             })
#         windows_df = pd.DataFrame(window_rows)
#     else:
#         windows_df = pd.DataFrame(columns=[
#             "window_id", "window_label", "events", "movement_events",
#             "click_events", "key_down_timing_events", "key_up_timing_events",
#             "direction_change_estimate", "normalised_path_length",
#             "mean_normalised_step"
#         ])

#     elapsed = 0.0
#     if st.session_state["dux_live_started_at"] is not None:
#         elapsed = max(0.0, time.time() - st.session_state["dux_live_started_at"])

#     st.markdown("---")
#     st.subheader(tr("Live interaction intelligence"))
#     m1, m2, m3, m4 = st.columns(4)
#     m1.metric(tr("Session duration"), f"{elapsed:,.1f}s")
#     m2.metric(tr("Captured events"), f"{len(event_df):,}")
#     m3.metric(tr("Movement events"), f"{int((event_df['type']=='move').sum()) if not event_df.empty else 0:,}")
#     m4.metric(tr("Click events"), f"{int((event_df['type']=='click').sum()) if not event_df.empty else 0:,}")

#     st.markdown("### " + tr("Neural Interaction Trace"))
#     st.caption(tr("The trace is reconstructed from real pointer events captured inside the consented canvas. Purple points represent clicks; the green point is the latest cursor position."))
#     if not event_df.empty:
#         moves_plot = event_df[event_df["type"] == "move"].copy()
#         clicks_plot = event_df[event_df["type"] == "click"].copy()
#         fig = go.Figure()
#         if not moves_plot.empty:
#             fig.add_trace(go.Scatter(
#                 x=pd.to_numeric(moves_plot["x"], errors="coerce"),
#                 y=pd.to_numeric(moves_plot["y"], errors="coerce"),
#                 mode="lines",
#                 line=dict(color="#43D9CE", width=2.5),
#                 name=tr("Mouse trajectory")
#             ))
#             last = moves_plot.iloc[-1]
#             fig.add_trace(go.Scatter(
#                 x=[last["x"]], y=[last["y"]], mode="markers",
#                 marker=dict(size=15, color="#42D6A4", line=dict(color="#E8F0FA", width=2)),
#                 name=tr("Current cursor")
#             ))
#         if not clicks_plot.empty:
#             fig.add_trace(go.Scatter(
#                 x=pd.to_numeric(clicks_plot["x"], errors="coerce"),
#                 y=pd.to_numeric(clicks_plot["y"], errors="coerce"),
#                 mode="markers",
#                 marker=dict(size=11, color="#B39AFF", line=dict(color="#FFFFFF", width=1)),
#                 name=tr("Click events")
#             ))
#         fig.update_yaxes(autorange="reversed", range=[1, 0], title=tr("Normalised vertical position"))
#         fig.update_xaxes(range=[0, 1], title=tr("Normalised horizontal position"))
#         fig = plotly_theme(fig, height=430)
#         fig.update_layout(legend=dict(orientation="h", y=-0.18))
#         st.plotly_chart(fig, use_container_width=True)
#     else:
#         st.info(tr("Start a session, then move and click inside the canvas to create your live interaction trace."))

#     st.markdown("### " + tr("Five-second Interaction Windows"))
#     if not windows_df.empty:
#         fig_w = go.Figure()
#         fig_w.add_trace(go.Bar(x=windows_df["window_label"], y=windows_df["events"], name=tr("Events")))
#         fig_w.add_trace(go.Scatter(x=windows_df["window_label"], y=windows_df["click_events"], name=tr("Clicks"), mode="lines+markers", yaxis="y2", line=dict(color="#B39AFF", width=2)))
#         fig_w.update_layout(
#             yaxis=dict(title=tr("Event count")),
#             yaxis2=dict(title=tr("Click count"), overlaying="y", side="right", showgrid=False),
#         )
#         st.plotly_chart(plotly_theme(fig_w, 330), use_container_width=True)
#         st.dataframe(windows_df, use_container_width=True, hide_index=True)
#     else:
#         st.info(tr("Five-second windows will appear as events are collected."))

#     st.markdown("---")
#     st.subheader(tr("Model inference readiness"))
#     if bundle is None:
#         st.error(tr("The selected trained model is unavailable. Live inference cannot run until the model bundle is loaded."))
#     else:
#         model_features = list(bundle.get("feature_columns", []))
#         st.metric(tr("Required model features"), len(model_features))
#         st.warning(tr("Research integrity: the browser collector currently produces event-level traces and descriptive five-second summaries. It does not yet reproduce the audited 77-feature DUX feature-engineering pipeline. Therefore, live XGBoost predictions are intentionally disabled rather than feeding guessed or fabricated feature values into the trained model."))
#         st.caption(tr("Offline inference on validated 77-feature DUX windows remains available in Detection Studio. The live engine must be connected to the exact audited feature builder before predictions can be enabled."))

#     if not event_df.empty:
#         st.download_button(
#             tr("⬇ Download captured event data (CSV)"),
#             data=event_df.to_csv(index=False).encode("utf-8"),
#             file_name="dux_live_interaction_events.csv",
#             mime="text/csv",
#             use_container_width=True
#         )
#         st.download_button(
#             tr("⬇ Download five-second interaction summary (CSV)"),
#             data=windows_df.to_csv(index=False).encode("utf-8"),
#             file_name="dux_live_5s_windows.csv",
#             mime="text/csv",
#             use_container_width=True
#         )

#     if active:
#         st.info(tr("Live capture is active. This page refreshes as interaction batches arrive. Use Stop session to end collection."))
#         time.sleep(0.4)
#         st.rerun()

# # 14. GLOBAL FOOTER


# st.markdown("---")

# left, right = st.columns(2)

# with left:
#     st.caption(
#         "DUX-AWARE INTELLIGENCE PLATFORM · RESEARCH PROTOTYPE"
#     )

# with right:
#     st.caption(
#         "Machine Learning-Based Behavioural Signal Analysis"
#     )




















from pathlib import Path
import io
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import streamlit.components.v1 as components
import time
import json


# 1. CONFIGURATION


st.set_page_config(
    page_title="DUX-Aware Intelligence Platform",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

APP_DIR = Path(__file__).resolve().parent

PROJECT_DIR = APP_DIR.parent

# Browser-based, consent-gated interaction collector. The component is
# generated locally so the app remains easy to install as a two-file bundle.
LIVE_COMPONENT_DIR = APP_DIR / "live_collector"
LIVE_COMPONENT_DIR.mkdir(exist_ok=True)
LIVE_COMPONENT_HTML = r"""<!doctype html>
<html><head><meta charset="utf-8">
<style>
html,body{margin:0;background:#0b1120;color:#e8f0fa;font-family:Inter,Arial,sans-serif}
.wrap{border:1px solid #26364d;border-radius:16px;padding:14px;background:linear-gradient(145deg,#111c2e,#101a30)}
.top{display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;color:#9fb2c9;font-size:12px}
.dot{display:inline-block;width:8px;height:8px;border-radius:50%;background:#42d6a4;margin-right:7px}
canvas{display:block;width:100%;height:360px;background:radial-gradient(ellipse at center,#14253c,#080f1d);border-radius:12px;touch-action:none;cursor:crosshair}
.hint{font-size:12px;color:#8ea3bb;margin-top:10px;line-height:1.5}
</style></head><body>
<div class="wrap">
 <div class="top"><span id="status">COLLECTOR READY · CONSENT REQUIRED</span><span id="count">0 events</span></div>
 <canvas id="pad" width="1100" height="440" tabindex="0" aria-label="Interaction capture area"></canvas>
 <div class="hint" id="hint">When monitoring is started, move and click inside this area. Keyboard timing is captured only while this area is focused; actual keys and typed text are never stored.</div>
</div>
<script>
(function(){
 const canvas=document.getElementById('pad'),ctx=canvas.getContext('2d');
 const status=document.getElementById('status'),count=document.getElementById('count');
 let active=false, events=[], sent=0, lastMove=0, downKeys=new Map(), seq=0, sessionStart=0;
 let points=[], clicks=[], currentLabels={events:'events'};
 function post(type,value){
   window.parent.postMessage({isStreamlitMessage:true,type:type,...value},"*");
 }
 function ready(){post("streamlit:componentReady",{apiVersion:1});post("streamlit:setFrameHeight",{height:485});}
 function render(args){
   const cfg=(args&&args.args)||{};
   const lang=cfg.lang||'en';
   const labels={
     en:{ready:'COLLECTOR READY · CONSENT REQUIRED',live:'● LIVE CAPTURE ACTIVE',hint:'When monitoring is started, move and click inside this area. Keyboard timing is captured only while this area is focused; actual keys and typed text are never stored.',events:'events'},
     ar:{ready:'أداة الجمع جاهزة · تتطلب الموافقة',live:'● الجمع المباشر نشط',hint:'بعد بدء المراقبة، حرّك المؤشر وانقر داخل هذه المنطقة. يُلتقط توقيت لوحة المفاتيح فقط عندما تكون المنطقة نشطة، ولا تُحفظ المفاتيح الفعلية أو النصوص المكتوبة.',events:'أحداث'},
     zh:{ready:'采集器就绪 · 需要用户同意',live:'● 实时采集已启动',hint:'开始监测后，请在此区域内移动并点击。仅当此区域获得焦点时记录键盘时间，不会保存实际按键或输入文本。',events:'个事件'}
   }[lang]||{events:'events'};
   currentLabels=labels;
   const was=active; active=!!cfg.active;
   if(labels){document.getElementById('hint').textContent=labels.hint;count.textContent='0 '+labels.events;}
   if(active&&!was){events=[];sent=0;points=[];clicks=[];downKeys.clear();sessionStart=performance.now();seq=0;}
   status.textContent=active?labels.live:labels.ready;
   status.style.color=active?"#42d6a4":"#9fb2c9";
   draw();
 }
 window.addEventListener("message",e=>{
   if(e.data && e.data.type==="streamlit:render") render(e.data);
 });
 function record(type,x=null,y=null,extra={}){
   if(!active)return;
   const item={t:Math.round(performance.now()-sessionStart),type,x,y,...extra};
   events.push(item);
   if(events.length>12000)events=events.slice(-12000);
 }
 function pos(e){const r=canvas.getBoundingClientRect();return {x:Math.max(0,Math.min(1,(e.clientX-r.left)/r.width)),y:Math.max(0,Math.min(1,(e.clientY-r.top)/r.height))};}
 canvas.addEventListener('pointermove',e=>{
   if(!active)return; const p=pos(e);record('move',p.x,p.y);points.push([p.x*1100,p.y*440]);
   if(points.length>1800)points.shift();draw();
 });
 canvas.addEventListener('pointerdown',e=>{
   if(!active)return;canvas.focus();const p=pos(e);record('click',p.x,p.y,{button:e.button});
   clicks.push([p.x*1100,p.y*440]);draw();
 });
 canvas.addEventListener('keydown',e=>{
   if(!active)return;e.preventDefault();const now=performance.now();
   if(!downKeys.has(e.code)){downKeys.set(e.code,now);record('key_down');}
 });
 canvas.addEventListener('keyup',e=>{
   if(!active)return;e.preventDefault();const now=performance.now(),start=downKeys.get(e.code);
   if(start!==undefined){record('key_up',null,null,{hold_ms:Math.max(0,now-start)});downKeys.delete(e.code);}
 });
 function draw(){
   ctx.clearRect(0,0,1100,440);
   ctx.strokeStyle='rgba(67,217,206,.08)';ctx.lineWidth=1;
   for(let x=0;x<1100;x+=55){ctx.beginPath();ctx.moveTo(x,0);ctx.lineTo(x,440);ctx.stroke();}
   for(let y=0;y<440;y+=55){ctx.beginPath();ctx.moveTo(0,y);ctx.lineTo(1100,y);ctx.stroke();}
   if(points.length>1){ctx.beginPath();points.forEach((p,i)=>i?ctx.lineTo(p[0],p[1]):ctx.moveTo(p[0],p[1]));
     ctx.strokeStyle='#43d9ce';ctx.lineWidth=3;ctx.shadowColor='#43d9ce';ctx.shadowBlur=12;ctx.stroke();ctx.shadowBlur=0;}
   clicks.forEach(p=>{ctx.beginPath();ctx.arc(p[0],p[1],7,0,Math.PI*2);ctx.fillStyle='#b39aff';ctx.fill();ctx.strokeStyle='#fff';ctx.stroke();});
   if(points.length){const p=points[points.length-1];ctx.beginPath();ctx.arc(p[0],p[1],9,0,Math.PI*2);ctx.fillStyle='#42d6a4';ctx.fill();ctx.strokeStyle='#e8f0fa';ctx.lineWidth=2;ctx.stroke();}
   count.textContent=events.length+' '+currentLabels.events;
 }
 function flush(){
   if(!active || sent>=events.length)return;
   const batch=events.slice(sent);sent=events.length;seq++;
   post("streamlit:setComponentValue",{value:{seq,events:batch,elapsed_ms:Math.round(performance.now()-sessionStart)}});
 }
 setInterval(flush,700);
 ready();
})();
</script></body></html>"""
(LIVE_COMPONENT_DIR / "index.html").write_text(LIVE_COMPONENT_HTML, encoding="utf-8")
dux_live_component = components.declare_component("dux_aware_live_collector", path=str(LIVE_COMPONENT_DIR))

MODEL_PATHS = {
    "Any Positive": (
        PROJECT_DIR / "08_Advanced_XGBoost_Research"
        / "any_positive" / "FINAL_XGBOOST_MODEL.joblib"
    ),
    "Moderate or Higher (33)": (
        PROJECT_DIR / "08_Advanced_XGBoost_Research"
        / "moderate_or_higher_33" / "FINAL_XGBOOST_MODEL.joblib"
    )
}

COLORS = {
    "background": "#0B1120",
    "surface": "#111C2E",
    "surface2": "#17253A",
    "border": "#26364D",
    "text": "#E8F0FA",
    "muted": "#8EA3BB",
    "cyan": "#43D9CE",
    "blue": "#789BFF",
    "purple": "#B39AFF",
    "green": "#42D6A4",
    "orange": "#FFB86B",
    "red": "#FF7185"
}



# 2. COMPLETE INTERFACE LOCALISATION (EN / AR / ZH-CN)


LANGUAGES = {"English": "en", "العربية": "ar", "中文（简体）": "zh"}
UI_TRANSLATIONS = {
"en": {},
"ar": {
"Interface language":"لغة الواجهة","WORKSPACE":"مساحة العمل",
"Overview":"نظرة عامة","Detection Studio":"مختبر الكشف",
"Dataset Explorer":"مستكشف البيانات","Model Intelligence":"ذكاء النماذج",
"Live Interaction":"التفاعل المباشر","Active detection model":"نموذج الكشف النشط",
"DUX-AWARE":"DUX-AWARE","INTELLIGENCE PLATFORM":"منصة الذكاء",
"HUMAN INTERACTION ANALYTICS":"تحليلات التفاعل البشري",
"MODEL CONNECTED":"النموذج متصل","MODEL UNAVAILABLE":"النموذج غير متاح",
"Model loading error:":"خطأ في تحميل النموذج:",
"Understand Interaction.<br>Support Better Learning.":"افهم التفاعل.<br>وادعم تعلماً أفضل.",
"An intelligent research platform that analyses interaction behaviour using machine learning to identify signals associated with confusion in the DUX dataset.":"منصة بحثية ذكية تحلل سلوك التفاعل باستخدام التعلم الآلي لاكتشاف الإشارات المرتبطة بالارتباك في مجموعة بيانات DUX.",
"Platform at a glance":"نظرة عامة على المنصة","Current model integration and research environment.":"تكامل النموذج وبيئة البحث الحالية.",
"Engineered Features":"الخصائص المُهندسة","Model input dimensions":"أبعاد مدخلات النموذج",
"Integrated Models":"النماذج المدمجة","Trained XGBoost bundles":"حزمتا XGBoost مدرّبتان",
"Decision Threshold":"عتبة القرار","Dataset Status":"حالة مجموعة البيانات",
"Not loaded":"لم يتم التحميل","Upload a dataset in Detection Studio":"ارفع مجموعة بيانات في مختبر الكشف",
"Intelligence workspace":"مساحة عمل الذكاء","Navigate through the research and analysis modules.":"تنقّل بين وحدات البحث والتحليل.",
"Run trained models on processed DUX windows.":"شغّل النماذج المدرّبة على نوافذ DUX المعالجة.",
"Inspect behavioural windows and data structure.":"افحص نوافذ السلوك وبنية البيانات.",
"Review model architecture and parameters.":"راجع بنية النموذج ومعاملاته.",
"Future real-time interaction collection.":"جمع التفاعلات مستقبلاً في الوقت الفعلي.",
"READY":"جاهز","PLANNED":"مخطط له","Model configuration":"إعدادات النموذج",
"Active research model.":"نموذج البحث النشط.","ACTIVE MODEL":"النموذج النشط",
"● Successfully loaded":"● تم التحميل بنجاح","FEATURE DIMENSIONS":"أبعاد الخصائص",
"Expected input columns":"أعمدة الإدخال المتوقعة","The active model could not be loaded.":"تعذر تحميل النموذج النشط.",
"Research note: DUX-Aware identifies signals associated with the dataset's operational confusion labels. Predictions are not psychological or clinical diagnoses.":"ملاحظة بحثية: يحدد DUX-Aware إشارات مرتبطة بتسميات الارتباك التشغيلية في البيانات. التنبؤات ليست تشخيصاً نفسياً أو طبياً.",
"Execute trained XGBoost models on processed 5-second DUX windows and inspect prediction probabilities.":"شغّل نماذج XGBoost المدرّبة على نوافذ DUX المعالجة ذات الخمس ثوانٍ وافحص احتمالات التنبؤ.",
"Load a valid model before running detection.":"حمّل نموذجاً صالحاً قبل تشغيل الكشف.",
"Active Model":"النموذج النشط","Input Features":"خصائص الإدخال",
"Input data":"بيانات الإدخال","Upload a processed dataset containing the exact 77 model features.":"ارفع مجموعة بيانات معالجة تحتوي على الخصائص الـ77 المطابقة للنموذج.",
"Select processed DUX windows":"اختر نوافذ DUX المعالجة","Dataset loaded:":"تم تحميل البيانات:",
"All model input features are available.":"جميع خصائص إدخال النموذج متوفرة.",
"Dataset is missing":"مجموعة البيانات ينقصها","required features.":"من الخصائص المطلوبة.",
"▶  EXECUTE DETECTION":"▶ تشغيل الكشف","Running XGBoost inference...":"جارٍ تنفيذ استدلال XGBoost...",
"Inference completed.":"اكتمل الاستدلال.","Could not read the uploaded dataset.":"تعذرت قراءة مجموعة البيانات المرفوعة.",
"These results were generated by a different model. Run detection again to use the currently selected model.":"تم إنشاء هذه النتائج باستخدام نموذج مختلف. أعد الكشف لاستخدام النموذج المحدد حالياً.",
"Detection results":"نتائج الكشف","Predictions generated by the selected trained model.":"التنبؤات الناتجة عن النموذج المدرّب المحدد.",
"Total Windows":"إجمالي النوافذ","Confusion Signals":"إشارات الارتباك","No Signal":"لا توجد إشارة",
"Mean Probability":"متوسط الاحتمال","Confusion Signal":"إشارة ارتباك","No Confusion Signal":"لا توجد إشارة ارتباك",
"Prediction Distribution":"توزيع التنبؤات","Prediction Probability Distribution":"توزيع احتمالات التنبؤ",
"Decision threshold":"عتبة القرار","Prediction table":"جدول التنبؤات",
"⬇ Download prediction results":"⬇ تنزيل نتائج التنبؤ","Dataset Explorer":"مستكشف البيانات",
"Explore processed behavioural windows, inspect features, and understand the structure of the DUX dataset.":"استكشف نوافذ السلوك المعالجة وافحص الخصائص وافهم بنية مجموعة بيانات DUX.",
"Upload a DUX dataset for exploration":"ارفع مجموعة بيانات DUX لاستكشافها","Dataset profile":"ملف تعريف البيانات",
"Rows":"الصفوف","Columns":"الأعمدة","Missing Values":"القيم المفقودة","Numeric Features":"الخصائص الرقمية",
"Missing Values by Feature":"القيم المفقودة حسب الخاصية","Top Features by Variance":"أعلى الخصائص حسب التباين",
"Feature inspection":"فحص الخصائص","Choose a numerical feature":"اختر خاصية رقمية",
"Dataset preview":"معاينة مجموعة البيانات","Dataset exploration failed.":"فشل استكشاف مجموعة البيانات.",
"Upload a processed dataset to inspect its structure. No sample data is generated automatically.":"ارفع مجموعة بيانات معالجة لفحص بنيتها. لا يتم إنشاء بيانات تجريبية تلقائياً.",
"Inspect the trained XGBoost model, feature schema, decision threshold and training metadata.":"افحص نموذج XGBoost المدرّب ومخطط الخصائص وعتبة القرار وبيانات التدريب الوصفية.",
"The selected model is unavailable.":"النموذج المحدد غير متاح.","Model specification":"مواصفات النموذج",
"Algorithm":"الخوارزمية","Feature Count":"عدد الخصائص","Window Duration":"مدة النافذة",
"Model metadata":"البيانات الوصفية للنموذج","Target definition":"تعريف الهدف","Target column":"عمود الهدف",
"Window duration":"مدة النافذة","Model file":"ملف النموذج","Model File Size":"حجم ملف النموذج",
"Model file exists.":"ملف النموذج موجود.","Feature schema":"مخطط الخصائص",
"The exact feature names expected by the trained pipeline.":"أسماء الخصائص الدقيقة التي يتوقعها مسار النموذج المدرّب.",
"Feature Index":"ترتيب الخاصية","Feature Name":"اسم الخاصية",
"⬇ Download model feature schema":"⬇ تنزيل مخطط خصائص النموذج",
"Explainable AI and SHAP-based feature attribution will be integrated after validating the inference data and background samples against the exact model pipeline.":"سيتم دمج الذكاء الاصطناعي القابل للتفسير وتحليل SHAP بعد التحقق من بيانات الاستدلال والعينات المرجعية وفق مسار النموذج الدقيق.",
"A future real-time behavioural analysis environment for consent-based interaction monitoring.":"بيئة مستقبلية لتحليل السلوك في الوقت الفعلي ومراقبة التفاعل بموافقة المستخدم.",
"COLLECTOR NOT CONNECTED":"أداة الجمع غير متصلة","Live monitoring architecture":"بنية المراقبة المباشرة",
"The planned pipeline for real-time model inference.":"المسار المخطط لاستدلال النموذج في الوقت الفعلي.",
"User Consent":"موافقة المستخدم","Explicit permission before collection.":"إذن صريح قبل جمع البيانات.",
"Event Collection":"جمع الأحداث","Capture interaction timing and permitted behavioural events.":"التقاط توقيت التفاعل والأحداث السلوكية المسموح بها.",
"5-Second Windows":"نوافذ خمس ثوانٍ","Organise events into the research window duration.":"تنظيم الأحداث ضمن نوافذ البحث الزمنية.",
"Feature Engineering":"هندسة الخصائص","Generate the exact 77 training features.":"إنشاء خصائص التدريب الـ77 المطابقة.",
"Model Inference":"استدلال النموذج","Run the selected XGBoost pipeline.":"تشغيل مسار XGBoost المحدد.",
"Adaptive Support":"الدعم التكيفي","Provide appropriate learning support.":"تقديم دعم تعليمي مناسب.",
"Privacy and user control":"الخصوصية وتحكم المستخدم",
"The collector must never record typed text, actual key values, passwords or form contents.":"يجب ألا تسجل أداة الجمع النص المكتوب أو قيم المفاتيح الفعلية أو كلمات المرور أو محتوى النماذج.",
"Real-time monitoring is not active. No interaction is currently being collected.":"المراقبة الفورية غير مفعّلة. لا يتم جمع أي تفاعل حالياً.",
"DUX-AWARE INTELLIGENCE PLATFORM · RESEARCH PROTOTYPE":"منصة DUX-AWARE للذكاء · نموذج بحثي أولي",
"Machine Learning-Based Behavioural Signal Analysis":"تحليل الإشارات السلوكية باستخدام التعلم الآلي",
"Not specified":"غير محدد","No sample data is generated automatically.":"لا يتم إنشاء بيانات تجريبية تلقائياً.",
"Live session control":"التحكم بالجلسة المباشرة",
"I understand and consent to collecting pointer events and keyboard timing in the interaction area. No typed content or actual key values will be stored.":"أفهم وأوافق على جمع أحداث المؤشر وتوقيت لوحة المفاتيح داخل منطقة التفاعل. لن يتم حفظ النص المكتوب أو قيم المفاتيح الفعلية.",
"▶ Start live session":"▶ بدء الجلسة المباشرة",
"■ Stop session":"■ إيقاف الجلسة",
"Reset session data":"إعادة ضبط بيانات الجلسة",
"Live interaction intelligence":"ذكاء التفاعل المباشر",
"Session duration":"مدة الجلسة",
"Captured events":"الأحداث الملتقطة",
"Movement events":"أحداث الحركة",
"Click events":"أحداث النقر",
"Neural Interaction Trace":"مسار التفاعل العصبي",
"The trace is reconstructed from real pointer events captured inside the consented canvas. Purple points represent clicks; the green point is the latest cursor position.":"يُعاد بناء المسار من أحداث المؤشر الفعلية الملتقطة داخل مساحة التفاعل المصرّح بها. تمثل النقاط البنفسجية النقرات وتمثل النقطة الخضراء أحدث موضع للمؤشر.",
"Mouse trajectory":"مسار الماوس",
"Current cursor":"موضع المؤشر الحالي",
"Normalised vertical position":"الموضع الرأسي المعياري",
"Normalised horizontal position":"الموضع الأفقي المعياري",
"Five-second Interaction Windows":"نوافذ التفاعل ذات الخمس ثوانٍ",
"Event count":"عدد الأحداث",
"Click count":"عدد النقرات",
"Events":"الأحداث",
"Clicks":"النقرات",
"Start a session, then move and click inside the canvas to create your live interaction trace.":"ابدأ الجلسة ثم حرّك الماوس وانقر داخل المساحة لإنشاء مسار التفاعل المباشر.",
"Five-second windows will appear as events are collected.":"ستظهر نوافذ الخمس ثوانٍ أثناء جمع الأحداث.",
"Model inference readiness":"جاهزية استدلال النموذج",
"The selected trained model is unavailable. Live inference cannot run until the model bundle is loaded.":"النموذج المدرّب المحدد غير متاح. لا يمكن تشغيل الاستدلال المباشر حتى يتم تحميل حزمة النموذج.",
"Required model features":"خصائص النموذج المطلوبة",
"Research integrity: the browser collector currently produces event-level traces and descriptive five-second summaries. It does not yet reproduce the audited 77-feature DUX feature-engineering pipeline. Therefore, live XGBoost predictions are intentionally disabled rather than feeding guessed or fabricated feature values into the trained model.":"نزاهة البحث: تنتج أداة الجمع الحالية مسارات على مستوى الأحداث وملخصات وصفية كل خمس ثوانٍ، لكنها لا تعيد بعد تنفيذ مسار هندسة خصائص DUX المدقق ذي الـ77 خاصية. لذلك تم تعطيل تنبؤات XGBoost المباشرة عمدًا بدل تمرير قيم تخمينية أو مصطنعة إلى النموذج المدرّب.",
"Offline inference on validated 77-feature DUX windows remains available in Detection Studio. The live engine must be connected to the exact audited feature builder before predictions can be enabled.":"لا يزال الاستدلال غير المباشر على نوافذ DUX الموثقة ذات الـ77 خاصية متاحًا في مختبر الكشف. يجب ربط المحرك المباشر بمولد الخصائص المدقق نفسه قبل تفعيل التنبؤات.",
"⬇ Download captured event data (CSV)":"⬇ تنزيل بيانات الأحداث الملتقطة (CSV)",
"⬇ Download five-second interaction summary (CSV)":"⬇ تنزيل ملخص التفاعل كل خمس ثوانٍ (CSV)",
"Live capture is active. This page refreshes as interaction batches arrive. Use Stop session to end collection.":"الجمع المباشر نشط. يتم تحديث الصفحة عند وصول دفعات الأحداث. استخدم إيقاف الجلسة لإنهاء الجمع."
},
"zh": {
"Interface language":"界面语言","WORKSPACE":"工作区","Overview":"总览","Detection Studio":"检测实验室",
"Dataset Explorer":"数据集浏览器","Model Intelligence":"模型智能分析","Live Interaction":"实时交互",
"Active detection model":"当前检测模型","INTELLIGENCE PLATFORM":"智能平台","HUMAN INTERACTION ANALYTICS":"人机交互分析",
"MODEL CONNECTED":"模型已连接","MODEL UNAVAILABLE":"模型不可用","Platform at a glance":"平台概览",
"Current model integration and research environment.":"当前模型集成与研究环境。",
"Engineered Features":"工程特征","Model input dimensions":"模型输入维度","Integrated Models":"集成模型",
"Trained XGBoost bundles":"已训练的 XGBoost 模型包","Decision Threshold":"决策阈值","Dataset Status":"数据集状态",
"Not loaded":"尚未加载","Upload a dataset in Detection Studio":"请在检测实验室上传数据集",
"Intelligence workspace":"智能工作区","Navigate through the research and analysis modules.":"浏览研究与分析模块。",
"Detection Studio":"检测实验室","Dataset Explorer":"数据集浏览器","Model Intelligence":"模型智能分析",
"Live Interaction":"实时交互","READY":"就绪","PLANNED":"计划中","Model configuration":"模型配置",
"Active research model.":"当前研究模型。","ACTIVE MODEL":"当前模型","FEATURE DIMENSIONS":"特征维度",
"Expected input columns":"预期输入列","Understand Interaction.<br>Support Better Learning.":"理解交互。<br>助力更好的学习。",
"An intelligent research platform that analyses interaction behaviour using machine learning to identify signals associated with confusion in the DUX dataset.":"一个利用机器学习分析交互行为、识别 DUX 数据集中与困惑相关信号的智能研究平台。",
"Execute trained XGBoost models on processed 5-second DUX windows and inspect prediction probabilities.":"在处理后的 DUX 五秒窗口数据上运行已训练的 XGBoost 模型并检查预测概率。",
"Load a valid model before running detection.":"运行检测前请加载有效模型。","Input data":"输入数据",
"Upload a processed dataset containing the exact 77 model features.":"上传包含模型所需全部 77 个特征的处理后数据集。",
"Select processed DUX windows":"选择处理后的 DUX 窗口","All model input features are available.":"模型所需输入特征均已具备。",
"▶  EXECUTE DETECTION":"▶ 执行检测","Running XGBoost inference...":"正在运行 XGBoost 推理...",
"Inference completed.":"推理已完成。","Detection results":"检测结果","Total Windows":"窗口总数",
"Confusion Signals":"困惑信号","No Signal":"无信号","Mean Probability":"平均概率",
"Prediction Distribution":"预测分布","Prediction Probability Distribution":"预测概率分布",
"Prediction table":"预测表格","⬇ Download prediction results":"⬇ 下载预测结果",
"Explore processed behavioural windows, inspect features, and understand the structure of the DUX dataset.":"探索处理后的行为窗口、检查特征并了解 DUX 数据集结构。",
"Upload a DUX dataset for exploration":"上传 DUX 数据集进行探索","Dataset profile":"数据集概况",
"Rows":"行数","Columns":"列数","Missing Values":"缺失值","Numeric Features":"数值特征",
"Missing Values by Feature":"各特征缺失值","Top Features by Variance":"方差最高的特征",
"Feature inspection":"特征检查","Choose a numerical feature":"选择一个数值特征","Dataset preview":"数据集预览",
"Inspect the trained XGBoost model, feature schema, decision threshold and training metadata.":"检查已训练的 XGBoost 模型、特征结构、决策阈值和训练元数据。",
"Model specification":"模型规格","Algorithm":"算法","Feature Count":"特征数量","Window Duration":"窗口时长",
"Model metadata":"模型元数据","Target definition":"目标定义","Target column":"目标列","Window duration":"窗口时长",
"Model file":"模型文件","Model File Size":"模型文件大小","Model file exists.":"模型文件存在。",
"Feature schema":"特征结构","The exact feature names expected by the trained pipeline.":"训练流程所需的准确特征名称。",
"Feature Index":"特征序号","Feature Name":"特征名称","⬇ Download model feature schema":"⬇ 下载模型特征结构",
"A future real-time behavioural analysis environment for consent-based interaction monitoring.":"未来的实时行为分析环境，基于用户同意进行交互监测。",
"COLLECTOR NOT CONNECTED":"采集器未连接","Live monitoring architecture":"实时监测架构",
"The planned pipeline for real-time model inference.":"实时模型推理的计划流程。",
"User Consent":"用户同意","Event Collection":"事件采集","5-Second Windows":"五秒窗口",
"Feature Engineering":"特征工程","Model Inference":"模型推理","Adaptive Support":"自适应支持",
"Privacy and user control":"隐私与用户控制",
"The collector must never record typed text, actual key values, passwords or form contents.":"采集器不得记录输入文本、实际按键值、密码或表单内容。",
"Real-time monitoring is not active. No interaction is currently being collected.":"实时监测尚未启用，目前不会收集任何交互数据。",
"DUX-AWARE INTELLIGENCE PLATFORM · RESEARCH PROTOTYPE":"DUX-AWARE 智能平台 · 研究原型",
"Machine Learning-Based Behavioural Signal Analysis":"基于机器学习的行为信号分析",
"Not specified":"未指定","Not loaded":"尚未加载",
"Live session control":"实时会话控制",
"I understand and consent to collecting pointer events and keyboard timing in the interaction area. No typed content or actual key values will be stored.":"我理解并同意在交互区域收集指针事件和键盘时间信息。系统不会保存输入文本或实际按键值。",
"▶ Start live session":"▶ 开始实时会话",
"■ Stop session":"■ 停止会话",
"Reset session data":"重置会话数据",
"Live interaction intelligence":"实时交互智能",
"Session duration":"会话时长",
"Captured events":"已捕获事件",
"Movement events":"移动事件",
"Click events":"点击事件",
"Neural Interaction Trace":"神经交互轨迹",
"The trace is reconstructed from real pointer events captured inside the consented canvas. Purple points represent clicks; the green point is the latest cursor position.":"轨迹根据授权交互区域内捕获的真实指针事件重建。紫色点表示点击，绿色点表示最新光标位置。",
"Mouse trajectory":"鼠标轨迹",
"Current cursor":"当前光标",
"Normalised vertical position":"标准化垂直位置",
"Normalised horizontal position":"标准化水平位置",
"Five-second Interaction Windows":"五秒交互窗口",
"Event count":"事件数量",
"Click count":"点击数量",
"Events":"事件",
"Clicks":"点击",
"Start a session, then move and click inside the canvas to create your live interaction trace.":"开始会话后，在画布内移动鼠标并点击，即可生成实时交互轨迹。",
"Five-second windows will appear as events are collected.":"收集事件时将显示五秒窗口。",
"Model inference readiness":"模型推理准备状态",
"The selected trained model is unavailable. Live inference cannot run until the model bundle is loaded.":"所选训练模型不可用。加载模型包后才能运行实时推理。",
"Required model features":"所需模型特征",
"Research integrity: the browser collector currently produces event-level traces and descriptive five-second summaries. It does not yet reproduce the audited 77-feature DUX feature-engineering pipeline. Therefore, live XGBoost predictions are intentionally disabled rather than feeding guessed or fabricated feature values into the trained model.":"研究完整性说明：当前浏览器采集器可生成事件轨迹和描述性五秒摘要，但尚未复现经过审计的 77 项 DUX 特征工程流程。因此，系统暂时禁用实时 XGBoost 预测，避免向模型输入猜测或伪造的特征值。",
"Offline inference on validated 77-feature DUX windows remains available in Detection Studio. The live engine must be connected to the exact audited feature builder before predictions can be enabled.":"检测实验室仍可对经过验证的 77 特征 DUX 窗口执行离线推理。只有连接完全一致且经过审计的特征构建器后，才能启用实时预测。",
"⬇ Download captured event data (CSV)":"⬇ 下载捕获的事件数据 (CSV)",
"⬇ Download five-second interaction summary (CSV)":"⬇ 下载五秒交互摘要 (CSV)",
"Live capture is active. This page refreshes as interaction batches arrive. Use Stop session to end collection.":"实时采集已启动。收到事件批次时页面会刷新。使用停止会话结束采集。"
}
}


# Additional localisation for Neural Trace Replay, Heatmap and Behavioural Signal Lab.
UI_TRANSLATIONS["ar"].update({
    "Neural Trace Replay":"إعادة تشغيل المسار العصبي",
    "Replay the captured cursor trajectory in timestamp order.":"أعد تشغيل مسار المؤشر المسجل حسب الترتيب الزمني.",
    "Replay controls":"أدوات إعادة التشغيل",
    "Replay position":"موضع التشغيل",
    "Replay timestamp":"الطابع الزمني للتشغيل",
    "Show full trace":"عرض المسار كاملاً",
    "Replay view":"عرض إعادة التشغيل",
    "No movement events are available for replay.":"لا توجد أحداث حركة متاحة لإعادة التشغيل.",
    "Interaction Heatmap":"خريطة كثافة التفاعل",
    "Spatial density of pointer movement and clicks inside the consented canvas.":"الكثافة المكانية لحركة المؤشر والنقرات داخل مساحة التفاعل الموافق عليها.",
    "Movement density":"كثافة الحركة",
    "Click density":"كثافة النقرات",
    "No movement data is available for the heatmap.":"لا توجد بيانات حركة متاحة لإنشاء خريطة الكثافة.",
    "Behavioural Signal Lab":"مختبر الإشارات السلوكية",
    "Descriptive indicators calculated from this live session. These are exploratory interaction measures, not validated confusion scores or clinical assessments.":"مؤشرات وصفية محسوبة من هذه الجلسة المباشرة. هذه مقاييس استكشافية للتفاعل وليست درجات ارتباك معتمدة أو تقييمات سريرية.",
    "Mean movement speed":"متوسط سرعة الحركة",
    "Median movement speed":"وسيط سرعة الحركة",
    "Movement path length":"طول مسار الحركة",
    "Pause intervals":"فترات التوقف",
    "Direction changes":"تغيرات الاتجاه",
    "Click rate":"معدل النقر",
    "Keyboard timing events":"أحداث توقيت لوحة المفاتيح",
    "Inter-event interval":"الفاصل بين الأحداث",
    "Behavioural indicators":"المؤشرات السلوكية",
    "Indicator":"المؤشر",
    "Observed value":"القيمة المرصودة",
    "Interpretation":"التفسير",
    "Exploratory only — no confusion classification is produced here.":"استكشافي فقط — لا يتم إصدار تصنيف للارتباك هنا.",
    "Insufficient movement data":"بيانات الحركة غير كافية",
    "Not enough events":"عدد الأحداث غير كافٍ",
    "Live session only":"الجلسة المباشرة فقط",
    "This analysis uses the events collected in the current session and does not infer missing events.":"يستخدم هذا التحليل الأحداث التي جُمعت في الجلسة الحالية ولا يستنتج أحداثاً مفقودة.",
})
UI_TRANSLATIONS["zh"].update({
    "Neural Trace Replay":"神经轨迹回放",
    "Replay the captured cursor trajectory in timestamp order.":"按时间顺序回放已捕获的光标轨迹。",
    "Replay controls":"回放控制",
    "Replay position":"回放位置",
    "Replay timestamp":"回放时间戳",
    "Show full trace":"显示完整轨迹",
    "Replay view":"回放视图",
    "No movement events are available for replay.":"没有可用于回放的移动事件。",
    "Interaction Heatmap":"交互热力图",
    "Spatial density of pointer movement and clicks inside the consented canvas.":"在用户同意的交互画布内显示指针移动和点击的空间密度。",
    "Movement density":"移动密度",
    "Click density":"点击密度",
    "No movement data is available for the heatmap.":"没有可用于生成热力图的移动数据。",
    "Behavioural Signal Lab":"行为信号实验室",
    "Descriptive indicators calculated from this live session. These are exploratory interaction measures, not validated confusion scores or clinical assessments.":"根据当前实时会话计算的描述性指标。这些是探索性交互测量，并非经过验证的困惑评分或临床评估。",
    "Mean movement speed":"平均移动速度",
    "Median movement speed":"移动速度中位数",
    "Movement path length":"移动路径长度",
    "Pause intervals":"暂停间隔",
    "Direction changes":"方向变化",
    "Click rate":"点击率",
    "Keyboard timing events":"键盘计时事件",
    "Inter-event interval":"事件间隔",
    "Behavioural indicators":"行为指标",
    "Indicator":"指标",
    "Observed value":"观测值",
    "Interpretation":"解释",
    "Exploratory only — no confusion classification is produced here.":"仅供探索——此处不会生成困惑分类。",
    "Insufficient movement data":"移动数据不足",
    "Not enough events":"事件数量不足",
    "Live session only":"仅限当前实时会话",
    "This analysis uses the events collected in the current session and does not infer missing events.":"此分析仅使用当前会话中收集的事件，不推断缺失事件。",
})

def _translate_value(value):
    if isinstance(value, str):
        table = UI_TRANSLATIONS.get(st.session_state.get("dux_language", "en"), {})
        # Longest phrases first prevents partial phrase collisions.
        for source in sorted(table, key=len, reverse=True):
            value = value.replace(source, table[source])
        return value
    if isinstance(value, tuple):
        return tuple(_translate_value(v) for v in value)
    if isinstance(value, list):
        return [_translate_value(v) for v in value]
    if isinstance(value, dict):
        return {_translate_value(k): _translate_value(v) for k, v in value.items()}
    return value

def tr(value):
    return _translate_value(value)



# 2. ADVANCED VISUAL THEME


st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --bg: #0B1120;
    --surface: #111C2E;
    --surface2: #17253A;
    --border: #26364D;
    --text: #E8F0FA;
    --muted: #8EA3BB;
    --cyan: #43D9CE;
    --blue: #789BFF;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
        radial-gradient(ellipse at 85% 0%, #172B43 0%, transparent 35%),
        linear-gradient(135deg, #0B1120 0%, #0D1524 100%);
    color: var(--text);
}

header[data-testid="stHeader"] {
    background: rgba(11,17,32,0.85);
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

section[data-testid="stSidebar"] {
    background: #0D1728;
    border-right: 1px solid #26364D;
}

section[data-testid="stSidebar"] > div {
    padding-top: 1.5rem;
}

h1, h2, h3 {
    color: #E8F0FA !important;
    letter-spacing: -0.6px;
}

p, label {
    color: #AFC0D3;
}

div[data-testid="stMetric"] {
    background: #111C2E;
    border: 1px solid #26364D;
    border-radius: 14px;
    padding: 18px 20px;
}

div[data-testid="stMetricLabel"] {
    color: #8EA3BB;
}

div[data-testid="stMetricValue"] {
    color: #E8F0FA;
    font-weight: 700;
}

div[data-testid="stFileUploader"] {
    background: #111C2E;
    border: 1px dashed #435D7C;
    border-radius: 14px;
    padding: 12px;
}

.stButton > button {
    background: linear-gradient(100deg, #20B9B0, #398FCE);
    color: #061522;
    border: none;
    border-radius: 10px;
    padding: 0.65rem 1.3rem;
    font-weight: 700;
    transition: 0.2s;
}

.stButton > button:hover {
    background: linear-gradient(100deg, #43D9CE, #789BFF);
    color: #061522;
    border: none;
    transform: translateY(-1px);
}

div[data-baseweb="select"] > div {
    background: #17253A;
    border-color: #354A65;
    border-radius: 9px;
}

hr {
    border-color: #26364D;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #26364D;
    border-radius: 12px;
}

div[data-testid="stAlert"] {
    border-radius: 12px;
}

.dux-brand {
    font-size: 24px;
    font-weight: 800;
    color: #F0F6FF;
    letter-spacing: -1px;
}

.dux-subbrand {
    font-size: 10px;
    color: #43D9CE;
    letter-spacing: 2px;
    font-weight: 700;
}

.dux-hero {
    background: linear-gradient(115deg, #142B42, #18243A 60%, #20294A);
    border: 1px solid #30445E;
    border-radius: 20px;
    padding: 30px;
    margin-bottom: 22px;
}

.dux-hero-title {
    font-size: 34px;
    font-weight: 800;
    color: #F1F6FF;
    letter-spacing: -1.3px;
}

.dux-hero-description {
    font-size: 14px;
    line-height: 1.8;
    color: #B4C6D9;
    max-width: 760px;
}

.dux-eyebrow {
    color: #43D9CE;
    font-size: 11px;
    letter-spacing: 2px;
    font-weight: 800;
    margin-bottom: 12px;
}

.dux-card {
    background: linear-gradient(145deg, #142238, #111C2E);
    border: 1px solid #2A3D56;
    border-radius: 16px;
    padding: 20px;
    min-height: 135px;
}

.dux-card-label {
    color: #91A7C0;
    font-size: 12px;
    font-weight: 600;
}

.dux-card-value {
    color: #F0F6FF;
    font-size: 29px;
    font-weight: 800;
    margin-top: 12px;
}

.dux-card-foot {
    color: #43D9CE;
    font-size: 11px;
    margin-top: 5px;
}

.dux-section-label {
    color: #43D9CE;
    font-size: 11px;
    letter-spacing: 1.8px;
    font-weight: 800;
}

.dux-status {
    display: inline-block;
    background: #123B36;
    color: #55E2B2;
    border: 1px solid #246A5D;
    padding: 6px 12px;
    border-radius: 20px;
    font-size: 11px;
    font-weight: 700;
}

.dux-status-muted {
    display: inline-block;
    background: #263449;
    color: #A9BED4;
    border: 1px solid #405570;
    padding: 6px 12px;
    border-radius: 20px;
    font-size: 11px;
    font-weight: 700;
}

.dux-sidebar-footer {
    color: #71869F;
    font-size: 10px;
    line-height: 1.7;
    margin-top: 25px;
}
</style>
""", unsafe_allow_html=True)


# 3. MODEL LOADING


@st.cache_resource
def load_model(path):
    return joblib.load(path)


def get_model(name):
    path = MODEL_PATHS[name]

    if not path.exists():
        raise FileNotFoundError(f"Model not found: {path}")

    return load_model(str(path))



# 4. DATASET FUNCTIONS


@st.cache_data
def read_dataset(file_bytes, filename):
    ext = Path(filename).suffix.lower()

    if ext in [".tsv", ".txt"]:
        return pd.read_csv(io.BytesIO(file_bytes), sep="\t")

    return pd.read_csv(io.BytesIO(file_bytes))


def run_inference(bundle, dataframe):
    features = bundle.get("feature_columns")

    if not features:
        raise ValueError("Model bundle has no feature_columns.")

    missing = [c for c in features if c not in dataframe.columns]

    if missing:
        raise ValueError(
            f"Missing {len(missing)} model features: "
            + ", ".join(missing[:12])
        )

    X = dataframe[features].copy()

    for col in features:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    all_missing = X.columns[X.isna().all()].tolist()

    if all_missing:
        raise ValueError(
            "Features contain no usable numeric values: "
            + ", ".join(all_missing[:12])
        )

    probabilities = bundle["pipeline"].predict_proba(X)[:, 1]

    threshold = float(bundle.get("threshold", 0.5))

    results = dataframe.copy()
    results["Confusion_Probability"] = probabilities
    results["Predicted_Confusion"] = (
        probabilities >= threshold
    ).astype(int)

    results["Prediction_Label"] = np.where(
        results["Predicted_Confusion"] == 1,
        "Confusion Signal",
        "No Confusion Signal"
    )

    return results, threshold



# 5. REUSABLE UI COMPONENTS


def hero(title, description, eyebrow="DUX-AWARE INTELLIGENCE"):
    st.markdown(
        f"""
        <div class="dux-hero">
            <div class="dux-eyebrow">{eyebrow}</div>
            <div class="dux-hero-title">{title}</div>
            <div class="dux-hero-description">{description}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def metric_card(label, value, foot, icon=""):
    st.markdown(
        f"""
        <div class="dux-card">
            <div class="dux-card-label">{icon} &nbsp; {label}</div>
            <div class="dux-card-value">{value}</div>
            <div class="dux-card-foot">{foot}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def section_title(title, subtitle=None):
    st.markdown(
        f'<div class="dux-section-label">{title.upper()}</div>',
        unsafe_allow_html=True
    )
    st.markdown(f"### {title}")

    if subtitle:
        st.caption(subtitle)


def plotly_theme(fig, height=340):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter", color="#AFC0D3"),
        height=height,
        margin=dict(l=15, r=15, t=45, b=15),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            borderwidth=0
        )
    )
    return fig



# 6. SIDEBAR NAVIGATION


with st.sidebar:

    language_label = st.selectbox(
        "Interface language",
        list(LANGUAGES.keys()),
        index=0,
        key="dux_language_selector",
        label_visibility="visible"
    )
    st.session_state["dux_language"] = LANGUAGES[language_label]

    # Translate all subsequent Streamlit text arguments without changing
    # internal page/model identifiers or data column names.
    if not st.session_state.get("_dux_i18n_patched", False):
        _dux_originals = {}
        for _name in (
            "markdown", "title", "header", "subheader", "caption", "write",
            "text", "info", "success", "warning", "error", "exception",
            "radio", "selectbox", "multiselect", "file_uploader", "button",
            "download_button", "spinner", "metric", "text_input"
        ):
            if hasattr(st, _name):
                _dux_originals[_name] = getattr(st, _name)
        def _make_translated(original, api_name):
            def _wrapped(*args, **kwargs):
                args = list(args)
                kwargs = dict(kwargs)
                # Keep stable internal option values unchanged; format_func
                # localises only what the user sees.
                if api_name in ("radio", "selectbox", "multiselect"):
                    if args:
                        args[0] = _translate_value(args[0])  # visible label
                    if len(args) > 1:
                        # options are internal keys used by page/model logic
                        pass
                    for key in ("label", "placeholder", "help"):
                        if key in kwargs:
                            kwargs[key] = _translate_value(kwargs[key])
                else:
                    args = [_translate_value(v) for v in args]
                    kwargs = {k: _translate_value(v) for k, v in kwargs.items()}
                return original(*args, **kwargs)
            return _wrapped
        for _name, _original in _dux_originals.items():
            setattr(st, _name, _make_translated(_original, _name))
        st.session_state["_dux_i18n_patched"] = True

    # Direction and typography follow the selected language across the app.
    _rtl = st.session_state["dux_language"] == "ar"
    st.markdown(
        f"<style>"
        f".stApp, [data-testid='stAppViewContainer'] {{direction:{'rtl' if _rtl else 'ltr'};}}"
        f"section[data-testid='stSidebar'] {{direction:{'rtl' if _rtl else 'ltr'};}}"
        f".stMarkdown, .stText, label, p, h1, h2, h3 {{text-align:{'right' if _rtl else 'left'};}}"
        f"div[data-testid='stMetric'] {{direction:{'rtl' if _rtl else 'ltr'};}}"
        f"</style>",
        unsafe_allow_html=True
    )

    st.markdown(
        """
        <div style="padding:5px 0 22px 0">
            <div style="font-size:30px">🧠</div>
            <div class="dux-brand">DUX-AWARE</div>
            <div class="dux-subbrand">INTELLIGENCE PLATFORM</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("---")

    page = st.radio(
        "WORKSPACE",
        [
            "Overview",
            "Detection Studio",
            "Dataset Explorer",
            "Model Intelligence",
            "Live Interaction"
        ],
        format_func=tr,
        label_visibility="visible"
    )

    st.markdown("---")

    st.markdown("**MODEL CONFIGURATION**")

    selected_model = st.selectbox(
        "Active detection model",
        list(MODEL_PATHS.keys()),
        format_func=tr
    )

    st.markdown("---")

    st.markdown(
        """
        <div class="dux-sidebar-footer">
            RESEARCH ENVIRONMENT<br>
            DUX DATASET · XGBOOST<br>
            77 ENGINEERED FEATURES<br><br>
            Privacy-first research prototype.<br>
            Not a clinical diagnostic system.
        </div>
        """,
        unsafe_allow_html=True
    )


# 7. LOAD ACTIVE MODEL


bundle = None
model_error = None

try:
    bundle = get_model(selected_model)
except Exception as exc:
    model_error = str(exc)

if bundle is not None:
    features = bundle.get("feature_columns", [])
    threshold = float(bundle.get("threshold", 0.5))
else:
    features = []
    threshold = None


# 8. GLOBAL HEADER


left, right = st.columns([3, 1])

with left:
    st.markdown(
        '<div class="dux-section-label">HUMAN INTERACTION ANALYTICS</div>',
        unsafe_allow_html=True
    )

with right:
    if bundle is not None:
        st.markdown(
            '<div style="text-align:right"><span class="dux-status">'
            '● MODEL CONNECTED</span></div>',
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            '<div style="text-align:right"><span class="dux-status-muted">'
            'MODEL UNAVAILABLE</span></div>',
            unsafe_allow_html=True
        )

if model_error:
    st.error(f"Model loading error: {model_error}")


# 9. OVERVIEW


if page == "Overview":

    hero(
        "Decoding Human Interaction.<br>"
        "Advancing Intelligent Learning.",
        "An AI-powered research platform designed to analyse "
        "human-computer interaction patterns, identify behavioural "
        "signals associated with confusion, and support adaptive "
        "learning through intelligent data-driven insights."
    )

    st.markdown("")

    section_title(
        "Platform at a glance",
        "Current model integration and research environment."
    )

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card(
            "Engineered Features",
            str(len(features)) if bundle else "—",
            "Model input dimensions",
            "◈"
        )

    with c2:
        metric_card(
            "Integrated Models",
            "02",
            "Trained XGBoost bundles",
            "◎"
        )

    with c3:
        metric_card(
            "Decision Threshold",
            f"{threshold:.4f}" if threshold is not None else "—",
            selected_model,
            "⌁"
        )

    with c4:
        metric_card(
            "Dataset Status",
            "Not loaded",
            "Upload a dataset in Detection Studio",
            "▦"
        )

    st.markdown("")

    left, right = st.columns([1.35, 1])

    with left:
        section_title(
            "Intelligence workspace",
            "Navigate through the research and analysis modules."
        )

        modules = [
            ("01", "Detection Studio", "Run trained models on processed DUX windows.", "READY"),
            ("02", "Dataset Explorer", "Inspect behavioural windows and data structure.", "READY"),
            ("03", "Model Intelligence", "Review model architecture and parameters.", "READY"),
            ("04", "Live Interaction", "Consent-based live interaction capture and analysis.", "READY")
        ]

        for number, name, desc, status in modules:
            with st.container(border=True):
                a, b, c = st.columns([0.5, 3, 1])

                a.markdown(f"**{number}**")
                b.markdown(f"**{name}**")
                b.caption(desc)

                if status == "READY":
                    c.markdown(
                        '<span class="dux-status">READY</span>',
                        unsafe_allow_html=True
                    )
                else:
                    c.markdown(
                        '<span class="dux-status-muted">PLANNED</span>',
                        unsafe_allow_html=True
                    )

    with right:
        section_title(
            "Model configuration",
            "Active research model."
        )

        if bundle:
            st.markdown(
                f"""
                <div class="dux-card">
                    <div class="dux-card-label">ACTIVE MODEL</div>
                    <div style="font-size:22px;font-weight:800;color:#F0F6FF;margin-top:12px">
                        {selected_model}
                    </div>
                    <div style="color:#43D9CE;margin-top:12px;font-size:13px">
                        ● Successfully loaded
                    </div>
                    <hr style="border-color:#26364D">
                    <div class="dux-card-label">FEATURE DIMENSIONS</div>
                    <div class="dux-card-value">{len(features)}</div>
                    <div class="dux-card-foot">Expected input columns</div>
                    <div class="dux-card-label" style="margin-top:18px">
                        DECISION THRESHOLD
                    </div>
                    <div class="dux-card-value">{threshold:.4f}</div>
                </div>
                """,
                unsafe_allow_html=True
            )
        else:
            st.error("The active model could not be loaded.")

    st.markdown("")
    st.info(
        "Research note: DUX-Aware identifies signals associated with "
        "the dataset's operational confusion labels. Predictions are "
        "not psychological or clinical diagnoses."
    )


# 10. DETECTION STUDIO


elif page == "Detection Studio":

    hero(
        "Detection Studio",
        "Execute trained XGBoost models on processed 5-second DUX "
        "windows and inspect prediction probabilities."
    )

    if bundle is None:
        st.error("Load a valid model before running detection.")
        st.stop()

    st.markdown("")

    c1, c2, c3 = st.columns(3)

    c1.metric("Active Model", selected_model)
    c2.metric("Input Features", len(features))
    c3.metric("Decision Threshold", f"{threshold:.4f}")

    section_title(
        "Input data",
        "Upload a processed dataset containing the exact 77 model features."
    )

    uploaded = st.file_uploader(
        "Select processed DUX windows",
        type=["csv", "tsv", "txt"],
        key="detection_upload"
    )

    if uploaded is not None:

        try:
            df = read_dataset(
                uploaded.getvalue(),
                uploaded.name
            )

            st.session_state["dux_uploaded_df"] = df
            st.session_state["dux_uploaded_name"] = uploaded.name

            st.success(
                f"Dataset loaded: {len(df):,} rows × {len(df.columns)} columns"
            )

            missing = [f for f in features if f not in df.columns]

            if missing:
                st.error(
                    f"Dataset is missing {len(missing)} required features."
                )
                st.code("\n".join(missing[:30]))
            else:
                st.success("All model input features are available.")

                if st.button(
                    "▶  EXECUTE DETECTION",
                    type="primary",
                    use_container_width=True
                ):

                    with st.spinner("Running XGBoost inference..."):
                        result, used_threshold = run_inference(
                            bundle,
                            df
                        )

                    st.session_state["dux_results"] = result
                    st.session_state["dux_threshold"] = used_threshold
                    st.session_state["dux_result_model"] = selected_model

                    st.success("Inference completed.")

        except Exception as exc:
            st.error("Could not read the uploaded dataset.")
            st.exception(exc)

    if "dux_results" in st.session_state:

        results = st.session_state["dux_results"]

        if st.session_state.get("dux_result_model") != selected_model:
            st.warning(
                "These results were generated by a different model. "
                "Run detection again to use the currently selected model."
            )

        else:
            st.markdown("---")

            section_title(
                "Detection results",
                "Predictions generated by the selected trained model."
            )

            total = len(results)
            positives = int(results["Predicted_Confusion"].sum())
            negatives = total - positives
            mean_probability = results["Confusion_Probability"].mean()

            a, b, c, d = st.columns(4)

            a.metric("Total Windows", f"{total:,}")
            b.metric("Confusion Signals", f"{positives:,}")
            c.metric("No Signal", f"{negatives:,}")
            d.metric("Mean Probability", f"{mean_probability:.3f}")

            left, right = st.columns(2)

            with left:
                fig = px.pie(
                    names=["Confusion Signal", "No Confusion Signal"],
                    values=[positives, negatives],
                    hole=0.65,
                    title=tr("Prediction Distribution"),
                    color_discrete_sequence=["#FF7185", "#43D9CE"]
                )
                fig.update_traces(
                    textposition="inside",
                    textinfo="percent+label"
                )
                st.plotly_chart(
                    plotly_theme(fig),
                    use_container_width=True
                )

            with right:
                fig = px.histogram(
                    results,
                    x="Confusion_Probability",
                    nbins=35,
                    title=tr("Prediction Probability Distribution"),
                    color_discrete_sequence=["#789BFF"]
                )

                fig.add_vline(
                    x=threshold,
                    line_dash="dash",
                    line_color="#FFB86B",
                    annotation_text="Decision threshold"
                )

                st.plotly_chart(
                    plotly_theme(fig),
                    use_container_width=True
                )

            section_title("Prediction table")

            st.dataframe(
                results,
                use_container_width=True,
                height=400
            )

            csv = results.to_csv(index=False).encode("utf-8")

            st.download_button(
                "⬇ Download prediction results",
                data=csv,
                file_name="DUX_Aware_Predictions.csv",
                mime="text/csv"
            )


# 11. DATASET EXPLORER


elif page == "Dataset Explorer":

    hero(
        "Dataset Explorer",
        "Explore processed behavioural windows, inspect features, "
        "and understand the structure of the DUX dataset."
    )

    uploaded = st.file_uploader(
        "Upload a DUX dataset for exploration",
        type=["csv", "tsv", "txt"],
        key="explorer_upload"
    )

    if uploaded is not None:

        try:
            df = read_dataset(
                uploaded.getvalue(),
                uploaded.name
            )

            st.session_state["dux_explorer_df"] = df

            section_title("Dataset profile")

            a, b, c, d = st.columns(4)

            a.metric("Rows", f"{len(df):,}")
            b.metric("Columns", f"{len(df.columns):,}")
            c.metric("Missing Values", f"{df.isna().sum().sum():,}")
            d.metric(
                "Numeric Features",
                str(len(df.select_dtypes(include=np.number).columns))
            )

            left, right = st.columns(2)

            with left:
                missing = (
                    df.isna().sum()
                    .sort_values(ascending=False)
                    .head(15)
                )

                missing_df = missing.reset_index()
                missing_df.columns = ["Feature", "Missing Values"]

                fig = px.bar(
                    missing_df,
                    x="Missing Values",
                    y="Feature",
                    orientation="h",
                    title=tr("Missing Values by Feature"),
                    color="Missing Values",
                    color_continuous_scale="Teal"
                )

                st.plotly_chart(
                    plotly_theme(fig),
                    use_container_width=True
                )

            with right:
                numeric = df.select_dtypes(include=np.number)

                if not numeric.empty:
                    variance = (
                        numeric.var()
                        .sort_values(ascending=False)
                        .head(15)
                        .reset_index()
                    )
                    variance.columns = ["Feature", "Variance"]

                    fig = px.bar(
                        variance,
                        x="Variance",
                        y="Feature",
                        orientation="h",
                        title=tr("Top Features by Variance"),
                        color="Variance",
                        color_continuous_scale="Blues"
                    )

                    st.plotly_chart(
                        plotly_theme(fig),
                        use_container_width=True
                    )

            section_title("Feature inspection")

            numeric_columns = list(
                df.select_dtypes(include=np.number).columns
            )

            if numeric_columns:

                chosen = st.selectbox(
                    "Choose a numerical feature",
                    numeric_columns
                )

                fig = px.histogram(
                    df,
                    x=chosen,
                    nbins=40,
                    title=tr("Distribution: ") + chosen,
                    color_discrete_sequence=["#43D9CE"]
                )

                st.plotly_chart(
                    plotly_theme(fig),
                    use_container_width=True
                )

            st.subheader("Dataset preview")

            st.dataframe(
                df.head(100),
                use_container_width=True,
                height=400
            )

        except Exception as exc:
            st.error("Dataset exploration failed.")
            st.exception(exc)

    else:
        st.info(
            "Upload a processed dataset to inspect its structure. "
            "No sample data is generated automatically."
        )


# 12. MODEL INTELLIGENCE


elif page == "Model Intelligence":

    hero(
        "Model Intelligence",
        "Inspect the trained XGBoost model, feature schema, "
        "decision threshold and training metadata."
    )

    if bundle is None:
        st.error("The selected model is unavailable.")
        st.stop()

    section_title("Model specification")

    a, b, c = st.columns(3)

    a.metric("Algorithm", "XGBoost")
    b.metric("Feature Count", len(features))
    c.metric("Window Duration", f"{bundle.get('window_seconds', '—')} sec")

    st.markdown("")

    left, right = st.columns(2)

    with left:
        st.markdown("#### Model metadata")

        metadata = {
            "Target definition": bundle.get("target_definition", "Not specified"),
            "Target column": bundle.get("target_column", "Not specified"),
            "Decision threshold": threshold,
            "Window duration": bundle.get("window_seconds", "Not specified"),
        }

        st.json(metadata)

    with right:
        st.markdown("#### Model file")

        path = MODEL_PATHS[selected_model]

        st.code(str(path), language="text")

        if path.exists():
            size_mb = path.stat().st_size / (1024 * 1024)
            st.metric("Model File Size", f"{size_mb:.2f} MB")
            st.success("Model file exists.")

    st.markdown("---")

    section_title(
        "Feature schema",
        "The exact feature names expected by the trained pipeline."
    )

    feature_df = pd.DataFrame({
        "Feature Index": range(1, len(features) + 1),
        "Feature Name": features
    })

    st.dataframe(
        feature_df,
        use_container_width=True,
        height=450
    )

    st.download_button(
        "⬇ Download model feature schema",
        data=feature_df.to_csv(index=False).encode("utf-8"),
        file_name="DUX_Model_Feature_Schema.csv",
        mime="text/csv"
    )

    st.info(
        "Explainable AI and SHAP-based feature attribution will be "
        "integrated after validating the inference data and background "
        "samples against the exact model pipeline."
    )


# 13. LIVE INTERACTION


elif page == "Live Interaction":

    hero(
        tr("Live Interaction"),
        tr("A consent-based live interaction workspace. Capture cursor movement and interaction timing inside the research area, build five-second windows, and inspect the live behavioural trace.")
    )

    st.markdown(
        """
        <div class="dux-card" style="border-left:4px solid #43D9CE">
        <b>Privacy-first collection</b><br>
        This module captures pointer movement/click coordinates only inside the
        interaction canvas below. It records keyboard event timing only while
        the canvas is focused; it never stores key identities, typed text,
        passwords, or form contents. It does not monitor other applications
        or the entire desktop.
        </div>
        """,
        unsafe_allow_html=True
    )

    if "dux_live_consent" not in st.session_state:
        st.session_state["dux_live_consent"] = False
    if "dux_live_active" not in st.session_state:
        st.session_state["dux_live_active"] = False
    if "dux_live_events" not in st.session_state:
        st.session_state["dux_live_events"] = []
    if "dux_live_last_seq" not in st.session_state:
        st.session_state["dux_live_last_seq"] = 0
    if "dux_live_started_at" not in st.session_state:
        st.session_state["dux_live_started_at"] = None

    st.subheader(tr("Live session control"))
    consent = st.checkbox(
        tr("I understand and consent to collecting pointer events and keyboard timing in the interaction area. No typed content or actual key values will be stored."),
        value=st.session_state["dux_live_consent"],
        key="dux_live_consent_checkbox"
    )
    st.session_state["dux_live_consent"] = consent

    c1, c2, c3 = st.columns([1, 1, 2])
    with c1:
        start_clicked = st.button(
            tr("▶ Start live session"),
            type="primary",
            disabled=(not consent or st.session_state["dux_live_active"]),
            use_container_width=True
        )
    with c2:
        stop_clicked = st.button(
            tr("■ Stop session"),
            disabled=(not st.session_state["dux_live_active"]),
            use_container_width=True
        )
    with c3:
        if st.button(tr("Reset session data"), disabled=st.session_state["dux_live_active"], use_container_width=True):
            st.session_state["dux_live_events"] = []
            st.session_state["dux_live_last_seq"] = 0
            st.session_state["dux_live_started_at"] = None
            st.rerun()

    if start_clicked:
        st.session_state["dux_live_events"] = []
        st.session_state["dux_live_last_seq"] = 0
        st.session_state["dux_live_started_at"] = time.time()
        st.session_state["dux_live_active"] = True
        st.rerun()

    if stop_clicked:
        st.session_state["dux_live_active"] = False
        st.rerun()

    active = st.session_state["dux_live_active"]
    component_value = dux_live_component(active=active, lang=st.session_state.get("dux_language", "en"), key="dux_live_canvas")

    if isinstance(component_value, dict):
        seq = int(component_value.get("seq", 0))
        if seq > st.session_state["dux_live_last_seq"]:
            incoming = component_value.get("events", [])
            if isinstance(incoming, list):
                st.session_state["dux_live_events"].extend(incoming)
                st.session_state["dux_live_events"] = st.session_state["dux_live_events"][-12000:]
            st.session_state["dux_live_last_seq"] = seq

    events = st.session_state["dux_live_events"]
    event_df = pd.DataFrame(events)

    # Convert relative event timestamps into five-second research windows.
    if not event_df.empty and "t" in event_df:
        event_df["t"] = pd.to_numeric(event_df["t"], errors="coerce")
        event_df["window_id"] = (event_df["t"].fillna(0) // 5000).astype(int)
        window_rows = []
        for wid, g in event_df.groupby("window_id", sort=True):
            moves = g[g["type"] == "move"].copy()
            clicks = int((g["type"] == "click").sum())
            key_downs = int((g["type"] == "key_down").sum())
            key_ups = int((g["type"] == "key_up").sum())
            if len(moves) > 1:
                xy = moves[["x", "y"]].apply(pd.to_numeric, errors="coerce").dropna()
                if len(xy) > 1:
                    dx = xy["x"].diff()
                    dy = xy["y"].diff()
                    dist = np.sqrt(dx.pow(2) + dy.pow(2)).dropna()
                    direction = np.arctan2(dy, dx)
                    turns = direction.diff().abs()
                    direction_shifts = int((turns > 0.65).sum())
                    path_length = float(dist.sum())
                    mean_step = float(dist.mean()) if len(dist) else 0.0
                else:
                    direction_shifts, path_length, mean_step = 0, 0.0, 0.0
            else:
                direction_shifts, path_length, mean_step = 0, 0.0, 0.0
            window_rows.append({
                "window_id": int(wid),
                "window_label": f"{int(wid)*5:02d}–{int(wid)*5+5:02d}s",
                "events": int(len(g)),
                "movement_events": int((g["type"] == "move").sum()),
                "click_events": clicks,
                "key_down_timing_events": key_downs,
                "key_up_timing_events": key_ups,
                "direction_change_estimate": direction_shifts,
                "normalised_path_length": path_length,
                "mean_normalised_step": mean_step
            })
        windows_df = pd.DataFrame(window_rows)
    else:
        windows_df = pd.DataFrame(columns=[
            "window_id", "window_label", "events", "movement_events",
            "click_events", "key_down_timing_events", "key_up_timing_events",
            "direction_change_estimate", "normalised_path_length",
            "mean_normalised_step"
        ])

    elapsed = 0.0
    if st.session_state["dux_live_started_at"] is not None:
        elapsed = max(0.0, time.time() - st.session_state["dux_live_started_at"])

    st.markdown("---")
    st.subheader(tr("Live interaction intelligence"))
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(tr("Session duration"), f"{elapsed:,.1f}s")
    m2.metric(tr("Captured events"), f"{len(event_df):,}")
    m3.metric(tr("Movement events"), f"{int((event_df['type']=='move').sum()) if not event_df.empty else 0:,}")
    m4.metric(tr("Click events"), f"{int((event_df['type']=='click').sum()) if not event_df.empty else 0:,}")

    st.markdown("### " + tr("Neural Interaction Trace"))
    st.caption(tr("The trace is reconstructed from real pointer events captured inside the consented canvas. Purple points represent clicks; the green point is the latest cursor position."))
    if not event_df.empty:
        moves_plot = event_df[event_df["type"] == "move"].copy()
        clicks_plot = event_df[event_df["type"] == "click"].copy()
        fig = go.Figure()
        if not moves_plot.empty:
            fig.add_trace(go.Scatter(
                x=pd.to_numeric(moves_plot["x"], errors="coerce"),
                y=pd.to_numeric(moves_plot["y"], errors="coerce"),
                mode="lines",
                line=dict(color="#43D9CE", width=2.5),
                name=tr("Mouse trajectory")
            ))
            last = moves_plot.iloc[-1]
            fig.add_trace(go.Scatter(
                x=[last["x"]], y=[last["y"]], mode="markers",
                marker=dict(size=15, color="#42D6A4", line=dict(color="#E8F0FA", width=2)),
                name=tr("Current cursor")
            ))
        if not clicks_plot.empty:
            fig.add_trace(go.Scatter(
                x=pd.to_numeric(clicks_plot["x"], errors="coerce"),
                y=pd.to_numeric(clicks_plot["y"], errors="coerce"),
                mode="markers",
                marker=dict(size=11, color="#B39AFF", line=dict(color="#FFFFFF", width=1)),
                name=tr("Click events")
            ))
        fig.update_yaxes(autorange="reversed", range=[1, 0], title=tr("Normalised vertical position"))
        fig.update_xaxes(range=[0, 1], title=tr("Normalised horizontal position"))
        fig = plotly_theme(fig, height=430)
        fig.update_layout(legend=dict(orientation="h", y=-0.18))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info(tr("Start a session, then move and click inside the canvas to create your live interaction trace."))

    st.markdown("### " + tr("Five-second Interaction Windows"))
    if not windows_df.empty:
        fig_w = go.Figure()
        fig_w.add_trace(go.Bar(x=windows_df["window_label"], y=windows_df["events"], name=tr("Events")))
        fig_w.add_trace(go.Scatter(x=windows_df["window_label"], y=windows_df["click_events"], name=tr("Clicks"), mode="lines+markers", yaxis="y2", line=dict(color="#B39AFF", width=2)))
        fig_w.update_layout(
            yaxis=dict(title=tr("Event count")),
            yaxis2=dict(title=tr("Click count"), overlaying="y", side="right", showgrid=False),
        )
        st.plotly_chart(plotly_theme(fig_w, 330), use_container_width=True)
        st.dataframe(windows_df, use_container_width=True, hide_index=True)
    else:
        st.info(tr("Five-second windows will appear as events are collected."))



    # 13A. NEURAL TRACE REPLAY
    st.markdown("---")
    st.subheader(tr("Neural Trace Replay"))
    st.caption(tr("Replay the captured cursor trajectory in timestamp order."))

    if not event_df.empty and {"t", "type", "x", "y"}.issubset(event_df.columns):
        replay_moves = event_df[event_df["type"] == "move"].copy()
        replay_moves["t"] = pd.to_numeric(replay_moves["t"], errors="coerce")
        replay_moves["x"] = pd.to_numeric(replay_moves["x"], errors="coerce")
        replay_moves["y"] = pd.to_numeric(replay_moves["y"], errors="coerce")
        replay_moves = replay_moves.dropna(subset=["t", "x", "y"]).sort_values("t")

        if len(replay_moves) >= 2:
            replay_min = int(replay_moves["t"].min())
            replay_max = int(replay_moves["t"].max())
            replay_at = st.slider(
                tr("Replay position"),
                min_value=replay_min,
                max_value=max(replay_min + 1, replay_max),
                value=replay_max,
                step=100,
                key="dux_trace_replay_position"
            )
            replay_visible = replay_moves[replay_moves["t"] <= replay_at]
            if replay_visible.empty:
                replay_visible = replay_moves.head(1)

            replay_fig = go.Figure()
            replay_fig.add_trace(go.Scatter(
                x=replay_visible["x"], y=replay_visible["y"],
                mode="lines", name=tr("Mouse trajectory"),
                line=dict(color="#43D9CE", width=2.5)
            ))
            replay_fig.add_trace(go.Scatter(
                x=[replay_visible.iloc[-1]["x"]],
                y=[replay_visible.iloc[-1]["y"]],
                mode="markers", name=tr("Current cursor"),
                marker=dict(size=14, color="#42D6A4",
                            line=dict(color="#E8F0FA", width=2))
            ))
            replay_clicks = event_df[
                (event_df["type"] == "click") &
                (pd.to_numeric(event_df["t"], errors="coerce") <= replay_at)
            ].copy()
            if not replay_clicks.empty:
                replay_fig.add_trace(go.Scatter(
                    x=pd.to_numeric(replay_clicks["x"], errors="coerce"),
                    y=pd.to_numeric(replay_clicks["y"], errors="coerce"),
                    mode="markers", name=tr("Click events"),
                    marker=dict(size=10, color="#B39AFF",
                                line=dict(color="#FFFFFF", width=1))
                ))
            replay_fig.update_xaxes(range=[0, 1], title=tr("Normalised horizontal position"))
            replay_fig.update_yaxes(range=[1, 0], title=tr("Normalised vertical position"))
            st.plotly_chart(plotly_theme(replay_fig, 390), use_container_width=True)
            st.caption(f"{tr('Replay timestamp')}: {replay_at / 1000:.1f}s / {replay_max / 1000:.1f}s")
        else:
            st.info(tr("No movement events are available for replay."))
    else:
        st.info(tr("No movement events are available for replay."))

    # 13B. SPATIAL INTERACTION HEATMAP
    st.markdown("---")
    st.subheader(tr("Interaction Heatmap"))
    st.caption(tr("Spatial density of pointer movement and clicks inside the consented canvas."))

    if not event_df.empty:
        heat_moves = event_df[event_df["type"] == "move"].copy()
        heat_moves["x"] = pd.to_numeric(heat_moves["x"], errors="coerce")
        heat_moves["y"] = pd.to_numeric(heat_moves["y"], errors="coerce")
        heat_moves = heat_moves.dropna(subset=["x", "y"])
        heat_clicks = event_df[event_df["type"] == "click"].copy()
        heat_clicks["x"] = pd.to_numeric(heat_clicks["x"], errors="coerce")
        heat_clicks["y"] = pd.to_numeric(heat_clicks["y"], errors="coerce")
        heat_clicks = heat_clicks.dropna(subset=["x", "y"])

        if not heat_moves.empty:
            heat_tab1, heat_tab2 = st.tabs([tr("Movement density"), tr("Click density")])
            with heat_tab1:
                move_heat = go.Figure(go.Histogram2d(
                    x=heat_moves["x"], y=heat_moves["y"],
                    nbinsx=32, nbinsy=20,
                    colorscale=[[0, "#101B2D"], [0.25, "#176B78"],
                                [0.6, "#27B9B0"], [1, "#D7FFF8"]],
                    colorbar=dict(title=tr("Movement density"))
                ))
                move_heat.update_xaxes(range=[0, 1], title=tr("Normalised horizontal position"))
                move_heat.update_yaxes(range=[1, 0], title=tr("Normalised vertical position"))
                st.plotly_chart(plotly_theme(move_heat, 390), use_container_width=True)
            with heat_tab2:
                if not heat_clicks.empty:
                    click_heat = go.Figure(go.Histogram2d(
                        x=heat_clicks["x"], y=heat_clicks["y"],
                        nbinsx=24, nbinsy=16,
                        colorscale="Purples",
                        colorbar=dict(title=tr("Click density"))
                    ))
                    click_heat.update_xaxes(range=[0, 1], title=tr("Normalised horizontal position"))
                    click_heat.update_yaxes(range=[1, 0], title=tr("Normalised vertical position"))
                    st.plotly_chart(plotly_theme(click_heat, 390), use_container_width=True)
                else:
                    st.info(tr("No movement data is available for the heatmap."))
        else:
            st.info(tr("No movement data is available for the heatmap."))
    else:
        st.info(tr("No movement data is available for the heatmap."))

    # 13C. DESCRIPTIVE BEHAVIOURAL SIGNAL LAB
    st.markdown("---")
    st.subheader(tr("Behavioural Signal Lab"))
    st.caption(tr("Descriptive indicators calculated from this live session. These are exploratory interaction measures, not validated confusion scores or clinical assessments."))

    if not event_df.empty:
        signal_rows = []
        signal_moves = event_df[event_df["type"] == "move"].copy()
        signal_moves["t"] = pd.to_numeric(signal_moves["t"], errors="coerce")
        signal_moves["x"] = pd.to_numeric(signal_moves["x"], errors="coerce")
        signal_moves["y"] = pd.to_numeric(signal_moves["y"], errors="coerce")
        signal_moves = signal_moves.dropna(subset=["t", "x", "y"]).sort_values("t")

        if len(signal_moves) >= 2:
            dx = signal_moves["x"].diff()
            dy = signal_moves["y"].diff()
            dt = signal_moves["t"].diff() / 1000.0
            distance = np.sqrt(dx.pow(2) + dy.pow(2))
            valid = (dt > 0) & distance.notna()
            speeds = (distance[valid] / dt[valid]).replace([np.inf, -np.inf], np.nan).dropna()
            path_length = float(distance.fillna(0).sum())
            pause_count = int(((dt >= 1.0) & (distance.fillna(0) <= 0.002)).sum())
            headings = np.arctan2(dy, dx)
            angle_delta = (headings.diff() + np.pi) % (2 * np.pi) - np.pi
            direction_changes = int((angle_delta.abs() >= 0.65).sum())
            mean_speed = float(speeds.mean()) if not speeds.empty else np.nan
            median_speed = float(speeds.median()) if not speeds.empty else np.nan
        else:
            path_length, pause_count, direction_changes = 0.0, 0, 0
            mean_speed, median_speed = np.nan, np.nan

        click_count = int((event_df["type"] == "click").sum())
        key_timing_count = int(event_df["type"].isin(["key_down", "key_up"]).sum())
        duration_s = max(float(pd.to_numeric(event_df["t"], errors="coerce").max()) / 1000.0, 0.001)
        click_rate = click_count / duration_s

        def _fmt_signal(v, suffix=""):
            return "—" if pd.isna(v) else f"{v:.4f}{suffix}"

        s1, s2, s3, s4 = st.columns(4)
        s1.metric(tr("Mean movement speed"), _fmt_signal(mean_speed, " norm/s"))
        s2.metric(tr("Median movement speed"), _fmt_signal(median_speed, " norm/s"))
        s3.metric(tr("Movement path length"), _fmt_signal(path_length))
        s4.metric(tr("Pause intervals"), f"{pause_count:,}")

        s5, s6, s7 = st.columns(3)
        s5.metric(tr("Direction changes"), f"{direction_changes:,}")
        s6.metric(tr("Click rate"), f"{click_rate:.3f}/s")
        s7.metric(tr("Keyboard timing events"), f"{key_timing_count:,}")

        signal_table = pd.DataFrame([
            {tr("Indicator"): tr("Mean movement speed"), tr("Observed value"): _fmt_signal(mean_speed, " norm/s")},
            {tr("Indicator"): tr("Median movement speed"), tr("Observed value"): _fmt_signal(median_speed, " norm/s")},
            {tr("Indicator"): tr("Movement path length"), tr("Observed value"): _fmt_signal(path_length)},
            {tr("Indicator"): tr("Pause intervals"), tr("Observed value"): pause_count},
            {tr("Indicator"): tr("Direction changes"), tr("Observed value"): direction_changes},
            {tr("Indicator"): tr("Click rate"), tr("Observed value"): f"{click_rate:.3f}/s"},
            {tr("Indicator"): tr("Keyboard timing events"), tr("Observed value"): key_timing_count},
        ])
        st.dataframe(signal_table, use_container_width=True, hide_index=True)
        st.info(tr("Exploratory only — no confusion classification is produced here."))
        st.caption(tr("This analysis uses the events collected in the current session and does not infer missing events."))
    else:
        st.info(tr("Not enough events"))


    st.markdown("---")
    st.subheader(tr("Model inference readiness"))
    if bundle is None:
        st.error(tr("The selected trained model is unavailable. Live inference cannot run until the model bundle is loaded."))
    else:
        model_features = list(bundle.get("feature_columns", []))
        st.metric(tr("Required model features"), len(model_features))
        st.warning(tr("Research integrity: the browser collector currently produces event-level traces and descriptive five-second summaries. It does not yet reproduce the audited 77-feature DUX feature-engineering pipeline. Therefore, live XGBoost predictions are intentionally disabled rather than feeding guessed or fabricated feature values into the trained model."))
        st.caption(tr("Offline inference on validated 77-feature DUX windows remains available in Detection Studio. The live engine must be connected to the exact audited feature builder before predictions can be enabled."))

    if not event_df.empty:
        st.download_button(
            tr("⬇ Download captured event data (CSV)"),
            data=event_df.to_csv(index=False).encode("utf-8"),
            file_name="dux_live_interaction_events.csv",
            mime="text/csv",
            use_container_width=True
        )
        st.download_button(
            tr("⬇ Download five-second interaction summary (CSV)"),
            data=windows_df.to_csv(index=False).encode("utf-8"),
            file_name="dux_live_5s_windows.csv",
            mime="text/csv",
            use_container_width=True
        )

    if active:
        st.info(tr("Live capture is active. This page refreshes as interaction batches arrive. Use Stop session to end collection."))
        time.sleep(0.4)
        st.rerun()

# 14. GLOBAL FOOTER


st.markdown("---")

left, right = st.columns(2)

with left:
    st.caption(
        "DUX-AWARE INTELLIGENCE PLATFORM · RESEARCH PROTOTYPE"
    )

with right:
    st.caption(
        "Machine Learning-Based Behavioural Signal Analysis"
    )

