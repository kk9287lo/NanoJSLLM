// NanoJSLLM UI i18n (30 languages + auto-detect) — Copyright (c) 2026 kk9287lo (Phoenix_APT) (MPL-2.0)
(function (G) {
  'use strict';

  const RTL = { ar: 1, he: 1, fa: 1 };
  const LANGS = [
    ['auto', 'Auto'],
    ['ja', '日本語'],
    ['en', 'English'],
    ['zh-CN', '简体中文'],
    ['zh-TW', '繁體中文'],
    ['ko', '한국어'],
    ['es', 'Español'],
    ['fr', 'Français'],
    ['de', 'Deutsch'],
    ['it', 'Italiano'],
    ['pt', 'Português'],
    ['ru', 'Русский'],
    ['ar', 'العربية'],
    ['hi', 'हिन्दी'],
    ['id', 'Bahasa Indonesia'],
    ['vi', 'Tiếng Việt'],
    ['th', 'ไทย'],
    ['tr', 'Türkçe'],
    ['nl', 'Nederlands'],
    ['pl', 'Polski'],
    ['uk', 'Українська'],
    ['sv', 'Svenska'],
    ['da', 'Dansk'],
    ['fi', 'Suomi'],
    ['nb', 'Norsk'],
    ['cs', 'Čeština'],
    ['el', 'Ελληνικά'],
    ['he', 'עברית'],
    ['fa', 'فارسی'],
    ['ro', 'Română'],
    ['hu', 'Magyar']
  ];

  // Compact dictionary: [subtitle, navEditor, navEmbed, navChat, secModel, secChat, secInspect, secEmbed,
  //   btnUrl, btnFile, btnSend, btnStop, btnClear, btnCopy, btnRun, btnOpenFile, btnUndo, btnRedo,
  //   btnRestore, btnDlOrig, btnVault, btnApply, btnRequant, btnStrip, btnMerge, btnExpGguf, btnExpSt, btnTest,
  //   lblInput, lblMax, lblTemp, lblTopk, lblSeed, lblStatusIdle, lblReady, lblLoading,
  //   edTitle, edVault, edOpen, edTensors, edMeta, edSelected, edQuant, edMerge, edExport,
  //   phUrl, phFilter, phMetaKey, phMetaVal, footLocal]
  const KEYS = [
    'subtitle', 'navEditor', 'navEmbed', 'navChat', 'secModel', 'secChat', 'secInspect', 'secEmbed',
    'btnUrl', 'btnFile', 'btnSend', 'btnStop', 'btnClear', 'btnCopy', 'btnRun', 'btnOpenFile', 'btnUndo', 'btnRedo',
    'btnRestore', 'btnDlOrig', 'btnVault', 'btnApply', 'btnRequant', 'btnStrip', 'btnMerge', 'btnExpGguf', 'btnExpSt', 'btnTest',
    'lblInput', 'lblMax', 'lblTemp', 'lblTopk', 'lblSeed', 'lblIdle', 'lblReady', 'lblLoading',
    'edTitle', 'edVault', 'edOpen', 'edTensors', 'edMeta', 'edSelected', 'edQuant', 'edMerge', 'edExport',
    'phUrl', 'phFilter', 'phMetaKey', 'phMetaVal', 'footLocal',
    'navMulti', 'secMesh', 'btnAddExt', 'btnPipe', 'btnDebate',
    'sessPersist', 'sessTab', 'sessOff', 'btnAttach', 'hintAttach', 'btnMmproj', 'lblAdvanced'
  ];

  const D = {
    ja: [
      '外部ライブラリなし・純粋なJSだけで動くローカルLLM (.gguf / .safetensors)', 'モデル編集', '埋込版', 'チャットへ戻る', 'モデル読み込み', 'チャット', 'モデルの中身', '埋め込み用コード',
      'URLから読込', 'ファイル選択', '送信', '停止', '履歴を消す', 'コピー', '実行', 'ファイルを開く', '元に戻す', 'やり直し',
      '最初に戻す', '元データを保存', '前回の退避を復元', '適用', '再量子化', '層を削除', '合成', '.ggufで保存', '.safetensorsで保存', '推論テスト',
      'メッセージ', '最大トークン', '温度', 'Top-K', 'シード', '未読み込み', '準備完了', '読み込み中...',
      'NanoJSLLM モデル編集', '元ファイル保護（バックアップ）', '開く', 'テンソル一覧', 'メタデータ', '選択テンソル', '量子化・層削除', '2モデル合成', '書き出し・確認',
      'モデルのURLを入力 (.gguf / .safetensors)', '名前で絞り込み...', 'キー', '値', 'ブラウザ内ローカル実行・外部送信なし',
      "マルチ・連携", "外部AI・LLM同士連携", "外部AI追加", "リレー実行", "AI討論",
      "セッション保持: ON (閉じても復元)", "セッション保持: タブ内のみ", "セッション保持: OFF (保存しない)", "ファイル添付 (画像 / 文書 / WAV)", "読める添付: 文書(.txt/.md/.json/.csv等) | 画像: Vision mmproj 未読込 | WAV: 長さ・Mel形状のみ", "Vision mmproj 読込", "詳細設定 (トークン数 / 温度 / Top-K / Top-P / 反復抑制 / シード)"
    ],
    en: [
      'Pure JS local LLM runner with zero dependencies (.gguf / .safetensors)', 'Model Editor', 'Embed', 'Back to Chat', 'Load Model', 'Chat', 'Inspector', 'Embed Code',
      'Load URL', 'Choose File', 'Send', 'Stop', 'Clear', 'Copy', 'Run', 'Open File', 'Undo', 'Redo',
      'Restore Original', 'Save Original', 'Restore Vault', 'Apply', 'Re-quantize', 'Strip Layer', 'Merge', 'Save .gguf', 'Save .safetensors', 'Test Inference',
      'Message', 'Max Tokens', 'Temperature', 'Top-K', 'Seed', 'Not loaded', 'Ready', 'Loading...',
      'NanoJSLLM Model Editor', 'Original Backup', 'Open', 'Tensors', 'Metadata', 'Selected Tensor', 'Quantize & Strip', 'Merge Models', 'Export & Test',
      'Model URL (.gguf / .safetensors)', 'Filter by name...', 'Key', 'Value', 'Runs locally in your browser',
      "Multi & Mesh", "External AI & Mesh", "Add External AI", "Run Pipeline", "AI Debate",
      "Keep Session: ON (Persist)", "Keep Session: Tab Only", "Keep Session: OFF (RAM Only)", "Attach Files (Image / Doc / WAV)", "Readable: Docs (.txt/.md/.json/.csv) | Image: load mmproj | WAV: metadata/mel only", "Load Vision mmproj", "Advanced (Max Tokens / Temp / Top-K / Top-P / Rep / Seed)"
    ],
    'zh-CN': [
      '零依赖纯 JS 本地 LLM 运行器 (.gguf / .safetensors)', '模型编辑', '嵌入版', '返回聊天', '加载模型', '聊天', '模型结构', '嵌入代码',
      '加载 URL', '选择文件', '发送', '停止', '清空', '复制', '运行', '打开文件', '撤销', '重做',
      '恢复原版', '保存原文件', '恢复备份', '应用', '重新量化', '删除层', '合并', '保存 .gguf', '保存 .safetensors', '推理测试',
      '输入', '最大 Token', '温度', 'Top-K', '种子', '未加载', '就绪', '加载中...',
      'NanoJSLLM 模型编辑器', '原文件备份', '打开', '张量列表', '元数据', '当前张量', '量化与删层', '模型合并', '导出与测试',
      '输入模型 URL (.gguf / .safetensors)', '按名称筛选...', '键', '值', '完全在浏览器本地运行',
      "多模型与联动", "外部 AI 与模型联动", "添加外部 AI", "流水线执行", "AI 讨论",
      "会话保持: 开 (关闭后恢复)", "会话保持: 仅当前标签页", "会话保持: 关 (仅内存)", "附加文件 (图片 / 文档 / WAV)", "可读附件: 文档(.txt/.md/.json/.csv) | 图片: 需加载 mmproj | WAV: 仅元数据/梅尔频谱", "加载 Vision mmproj", "高级设置 (Token / 温度 / Top-K / Top-P / 重复惩罚 / 种子)"
    ],
    'zh-TW': [
      '零相依純 JS 本機 LLM 執行器 (.gguf / .safetensors)', '模型編輯', '嵌入版', '返回聊天', '載入模型', '聊天', '模型結構', '嵌入程式碼',
      '載入 URL', '選擇檔案', '傳送', '停止', '清除', '複製', '執行', '開啟檔案', '復原', '重做',
      '還原原始檔', '儲存原始檔', '還原備份', '套用', '重新量化', '移除層', '合併', '儲存 .gguf', '儲存 .safetensors', '推論測試',
      '訊息', '最大 Token', '溫度', 'Top-K', '種子', '未載入', '就緒', '載入中...',
      'NanoJSLLM 模型編輯器', '原始檔案備份', '開啟', '張量清單', '中繼資料', '已選張量', '量化與刪層', '模型合併', '匯出與測試',
      '輸入模型 URL (.gguf / .safetensors)', '依名稱篩選...', '鍵', '值', '完全於瀏覽器本機執行',
      "多模型與聯動", "外部 AI 與模型聯動", "新增外部 AI", "管線執行", "AI 討論",
      "工作階段保持: 開 (關閉後還原)", "工作階段保持: 僅此分頁", "工作階段保持: 關 (僅記憶體)", "附加檔案 (圖片 / 文件 / WAV)", "可讀附件: 文件(.txt/.md/.json/.csv) | 圖片: 需載入 mmproj | WAV: 僅中繼資料/梅爾頻譜", "載入 Vision mmproj", "進階設定 (Token / 溫度 / Top-K / Top-P / 重複懲罰 / 種子)"
    ],
    ko: [
      '외부 의존성 없는 순수 JS 로컬 LLM (.gguf / .safetensors)', '모델 편집', '임베드', '채팅으로', '모델 불러오기', '채팅', '모델 검사', '임베드 코드',
      'URL 불러오기', '파일 선택', '보내기', '중지', '초기화', '복사', '실행', '파일 열기', '실행 취소', '다시 실행',
      '원본 복원', '원본 저장', '백업 복원', '적용', '재양자화', '레이어 삭제', '병합', '.gguf 저장', '.safetensors 저장', '추론 테스트',
      '메시지', '최대 토큰', '온도', 'Top-K', '시드', '미로드', '준비됨', '불러오는 중...',
      'NanoJSLLM 모델 편집기', '원본 백업', '열기', '텐서 목록', '메타데이터', '선택된 텐서', '양자화 및 레이어 삭제', '모델 병합', '내보내기 및 테스트',
      '모델 URL (.gguf / .safetensors)', '이름 필터...', '키', '값', '브라우저에서 로컬 실행',
      "멀티·연동", "외부 AI 및 LLM 연동", "외부 AI 추가", "파이프라인 실행", "AI 토론",
      "세션 유지: ON (닫아도 복원)", "세션 유지: 탭 내부만", "세션 유지: OFF (저장 안 함)", "파일 첨부 (이미지 / 문서 / WAV)", "읽기 가능: 문서(.txt/.md/.json/.csv) | 이미지: mmproj 필요 | WAV: 메타/멜만", "Vision mmproj 불러오기", "고급 설정 (토큰 / 온도 / Top-K / Top-P / 반복 억제 / 시드)"
    ],
    es: [
      'Ejecutor LLM local en JS puro sin dependencias (.gguf / .safetensors)', 'Editor', 'Incrustar', 'Volver al chat', 'Cargar modelo', 'Chat', 'Inspector', 'Código de inserción',
      'Cargar URL', 'Elegir archivo', 'Enviar', 'Detener', 'Limpiar', 'Copiar', 'Ejecutar', 'Abrir archivo', 'Deshacer', 'Rehacer',
      'Restaurar original', 'Guardar original', 'Restaurar copia', 'Aplicar', 'Recuantizar', 'Quitar capa', 'Fusionar', 'Guardar .gguf', 'Guardar .safetensors', 'Probar inferencia',
      'Mensaje', 'Tokens máx.', 'Temperatura', 'Top-K', 'Semilla', 'Sin cargar', 'Listo', 'Cargando...',
      'Editor de modelos NanoJSLLM', 'Copia de seguridad', 'Abrir', 'Tensores', 'Metadatos', 'Tensor seleccionado', 'Cuantizar y recortar', 'Fusionar modelos', 'Exportar y probar',
      'URL del modelo (.gguf / .safetensors)', 'Filtrar por nombre...', 'Clave', 'Valor', 'Ejecución local en el navegador',
      "Multi y Red", "IA Externa y Malla", "Añadir IA Externa", "Ejecutar Flujo", "Debate IA",
      "Mantener sesión: ON (Persistente)", "Mantener sesión: Solo pestaña", "Mantener sesión: OFF (Solo RAM)", "Adjuntar archivos (Imagen / Doc / WAV)", "Legible: Docs | Imagen: cargar mmproj | WAV: solo metadatos/mel", "Cargar Vision mmproj", "Avanzado (Tokens / Temp / Top-K / Top-P / Rep / Semilla)"
    ],
    fr: [
      'Moteur LLM local en JS pur sans dépendance (.gguf / .safetensors)', 'Éditeur', 'Intégrer', 'Retour au chat', 'Charger un modèle', 'Chat', 'Inspecteur', 'Code intégré',
      'Charger URL', 'Choisir un fichier', 'Envoyer', 'Arrêter', 'Effacer', 'Copier', 'Lancer', 'Ouvrir un fichier', 'Annuler', 'Rétablir',
      'Restaurer l’original', 'Sauver l’original', 'Restaurer sauvegarde', 'Appliquer', 'Requantifier', 'Retirer couche', 'Fusionner', 'Exporter .gguf', 'Exporter .safetensors', 'Tester',
      'Message', 'Tokens max', 'Température', 'Top-K', 'Graine', 'Non chargé', 'Prêt', 'Chargement...',
      'Éditeur NanoJSLLM', 'Sauvegarde originale', 'Ouvrir', 'Tenseurs', 'Métadonnées', 'Tenseur sélectionné', 'Quantification & couches', 'Fusionner', 'Exporter & tester',
      'URL du modèle (.gguf / .safetensors)', 'Filtrer par nom...', 'Clé', 'Valeur', 'Exécution locale dans le navigateur',
      "Multi & Mesh", "IA Externe & Maillage", "Ajouter IA Externe", "Pipeline", "Débat IA",
      "Session : ON (Persistante)", "Session : Onglet seul", "Session : OFF (RAM seule)", "Joindre fichiers (Image / Doc / WAV)", "Lisible : Docs | Image : charger mmproj | WAV : méta/mel seul", "Charger Vision mmproj", "Avancé (Tokens / Temp / Top-K / Top-P / Rép / Graine)"
    ],
    de: [
      'Lokale LLM-Engine in reinem JS ohne Abhängigkeiten (.gguf / .safetensors)', 'Editor', 'Einbetten', 'Zum Chat', 'Modell laden', 'Chat', 'Inspektor', 'Einbettungscode',
      'URL laden', 'Datei wählen', 'Senden', 'Stopp', 'Leeren', 'Kopieren', 'Start', 'Datei öffnen', 'Rückgängig', 'Wiederholen',
      'Original wiederherstellen', 'Original speichern', 'Backup laden', 'Anwenden', 'Neu quantisieren', 'Layer entfernen', 'Zusammenführen', 'Als .gguf speichern', 'Als .safetensors speichern', 'Testen',
      'Nachricht', 'Max. Token', 'Temperatur', 'Top-K', 'Seed', 'Nicht geladen', 'Bereit', 'Laden...',
      'NanoJSLLM Modell-Editor', 'Original-Backup', 'Öffnen', 'Tensoren', 'Metadaten', 'Ausgewählter Tensor', 'Quantisierung & Layer', 'Modelle mischen', 'Export & Test',
      'Modell-URL (.gguf / .safetensors)', 'Nach Name filtern...', 'Schlüssel', 'Wert', 'Läuft lokal im Browser',
      "Multi & Mesh", "Externe KI & Mesh", "Externe KI hinzu", "Pipeline", "KI-Debatte",
      "Sitzung: EIN (Dauerhaft)", "Sitzung: Nur Tab", "Sitzung: AUS (Nur RAM)", "Dateien anhängen (Bild / Dok / WAV)", "Lesbar: Doks | Bild: mmproj laden | WAV: nur Meta/Mel", "Vision mmproj laden", "Erweitert (Tokens / Temp / Top-K / Top-P / Rep / Seed)"
    ],
    it: [
      'Motore LLM locale in JS puro senza dipendenze (.gguf / .safetensors)', 'Editor', 'Incorpora', 'Torna alla chat', 'Carica modello', 'Chat', 'Ispettore', 'Codice embed',
      'Carica URL', 'Scegli file', 'Invia', 'Ferma', 'Pulisci', 'Copia', 'Esegui', 'Apri file', 'Annulla', 'Ripeti',
      'Ripristina originale', 'Salva originale', 'Ripristina backup', 'Applica', 'Riquantizza', 'Rimuovi livello', 'Unisci', 'Salva .gguf', 'Salva .safetensors', 'Testa',
      'Messaggio', 'Token max', 'Temperatura', 'Top-K', 'Seed', 'Non caricato', 'Pronto', 'Caricamento...',
      'Editor modelli NanoJSLLM', 'Backup originale', 'Apri', 'Tensori', 'Metadati', 'Tensore selezionato', 'Quantizza e riduci', 'Unisci modelli', 'Esporta e testa',
      'URL modello (.gguf / .safetensors)', 'Filtra per nome...', 'Chiave', 'Valore', 'Esecuzione locale nel browser',
      "Multi & Mesh", "IA Esterna e Mesh", "Aggiungi IA", "Pipeline", "Dibattito IA",
      "Sessione: ON (Persistente)", "Sessione: Solo scheda", "Sessione: OFF (Solo RAM)", "Allega file (Immagine / Doc / WAV)", "Leggibile: Doc | Immagine: carica mmproj | WAV: solo meta/mel", "Carica Vision mmproj", "Avanzate (Token / Temp / Top-K / Top-P / Rep / Seme)"
    ],
    pt: [
      'Motor LLM local em JS puro sem dependências (.gguf / .safetensors)', 'Editor', 'Incorporar', 'Voltar ao chat', 'Carregar modelo', 'Chat', 'Inspetor', 'Código embed',
      'Carregar URL', 'Escolher arquivo', 'Enviar', 'Parar', 'Limpar', 'Copiar', 'Executar', 'Abrir arquivo', 'Desfazer', 'Refazer',
      'Restaurar original', 'Salvar original', 'Restaurar backup', 'Aplicar', 'Requantizar', 'Remover camada', 'Mesclar', 'Salvar .gguf', 'Salvar .safetensors', 'Testar',
      'Mensagem', 'Tokens máx.', 'Temperatura', 'Top-K', 'Seed', 'Não carregado', 'Pronto', 'Carregando...',
      'Editor NanoJSLLM', 'Backup original', 'Abrir', 'Tensores', 'Metadados', 'Tensor selecionado', 'Quantizar e podar', 'Mesclar modelos', 'Exportar e testar',
      'URL do modelo (.gguf / .safetensors)', 'Filtrar por nome...', 'Chave', 'Valor', 'Executa localmente no navegador',
      "Multi & Mesh", "IA Externa e Malha", "Adicionar IA", "Pipeline", "Debate IA",
      "Manter sessão: ON (Persistente)", "Manter sessão: Só aba", "Manter sessão: OFF (Só RAM)", "Anexar arquivos (Imagem / Doc / WAV)", "Legível: Docs | Imagem: carregar mmproj | WAV: só meta/mel", "Carregar Vision mmproj", "Avançado (Tokens / Temp / Top-K / Top-P / Rep / Seed)"
    ],
    ru: [
      'Локальный LLM на чистом JS без зависимостей (.gguf / .safetensors)', 'Редактор', 'Встроить', 'К чату', 'Загрузить модель', 'Чат', 'Инспектор', 'Код встраивания',
      'Загрузить URL', 'Выбрать файл', 'Отправить', 'Стоп', 'Очистить', 'Копировать', 'Запуск', 'Открыть файл', 'Отмена', 'Повтор',
      'Восстановить оригинал', 'Сохранить оригинал', 'Из резервной копии', 'Применить', 'Переквантовать', 'Удалить слой', 'Объединить', 'Сохранить .gguf', 'Сохранить .safetensors', 'Тест',
      'Сообщение', 'Макс. токенов', 'Температура', 'Top-K', 'Сид', 'Не загружено', 'Готово', 'Загрузка...',
      'Редактор моделей NanoJSLLM', 'Резервная копия', 'Открыть', 'Тензоры', 'Метаданные', 'Выбранный тензор', 'Квантование и слои', 'Слияние моделей', 'Экспорт и тест',
      'URL модели (.gguf / .safetensors)', 'Фильтр по имени...', 'Ключ', 'Значение', 'Работает локально в браузере',
      "Мульти и Сеть", "Внешний ИИ и Связка", "Добавить ИИ", "Конвейер", "Дебаты ИИ",
      "Сессия: ВКЛ (Сохранять)", "Сессия: Только вкладка", "Сессия: ВЫКЛ (Только ОЗУ)", "Прикрепить (Изобр. / Док / WAV)", "Читаемо: Док | Изобр.: загрузите mmproj | WAV: мета/mel", "Загрузить Vision mmproj", "Дополнительно (Токены / Темп / Top-K / Top-P / Повтор / Сид)"
    ],
    ar: [
      'محرك LLM محلي بلغة JS خالصة بدون تبعيات (.gguf / .safetensors)', 'المحرر', 'تضمين', 'العودة للدردشة', 'تحميل نموذج', 'الدردشة', 'الفاحص', 'كود التضمين',
      'تحميل رابط', 'اختيار ملف', 'إرسال', 'إيقاف', 'مسح', 'نسخ', 'تشغيل', 'فتح ملف', 'تراجع', 'إعادة',
      'استعادة الأصل', 'حفظ الأصل', 'استعادة النسخة', 'تطبيق', 'إعادة التكميم', 'حذف طبقة', 'دمج', 'حفظ .gguf', 'حفظ .safetensors', 'اختبار',
      'الرسالة', 'أقصى رموز', 'الحرارة', 'Top-K', 'البذرة', 'غير محمل', 'جاهز', 'جارٍ التحميل...',
      'محرر نماذج NanoJSLLM', 'نسخة احتياطية أصلية', 'فتح', 'الموترات', 'البيانات الوصفية', 'الموتر المحدد', 'التكميم والطبقات', 'دمج النماذج', 'تصدير واختبار',
      'رابط النموذج (.gguf / .safetensors)', 'تصفية بالاسم...', 'المفتاح', 'القيمة', 'يعمل محلياً في المتصفح',
      "متعدد وربط", "ذكاء خارجي وربط", "إضافة ذكاء خارجي", "تشغيل متسلسل", "نقاش الذكاء",
      "حفظ الجلسة: تشغيل (دائم)", "حفظ الجلسة: التبويب فقط", "حفظ الجلسة: إيقاف (ذاكرة فقط)", "إرفاق ملفات (صورة / مستند / WAV)", "مقروء: مستندات | صورة: حمّل mmproj | WAV: بيانات وصفية فقط", "تحميل Vision mmproj", "إعدادات متقدمة (الرموز / الحرارة / Top-K / Top-P / التكرار / البذرة)"
    ],
    hi: [
      'बिना निर्भरता वाला शुद्ध JS लोकल LLM (.gguf / .safetensors)', 'संपादक', 'एम्बेड', 'चैट पर वापस', 'मॉडल लोड करें', 'चैट', 'निरीक्षक', 'एम्बेड कोड',
      'URL लोड करें', 'फ़ाइल चुनें', 'भेजें', 'रोकें', 'साफ़ करें', 'कॉपी', 'चलाएँ', 'फ़ाइल खोलें', 'पूर्ववत', 'पुनः करें',
      'मूल पुनर्स्थापित करें', 'मूल सहेजें', 'बैकअप लाएँ', 'लागू करें', 'पुनः क्वांटाइज़', 'लेयर हटाएँ', 'मर्ज करें', '.gguf सहेजें', '.safetensors सहेजें', 'परीक्षण',
      'संदेश', 'अधिकतम टोकन', 'तापमान', 'Top-K', 'सीड', 'लोड नहीं हुआ', 'तैयार', 'लोड हो रहा है...',
      'NanoJSLLM मॉडल संपादक', 'मूल बैकअप', 'खोलें', 'टेंसर', 'मेटाडेटा', 'चयनित टेंसर', 'क्वांटाइज़ व लेयर', 'मॉडल मर्ज', 'निर्यात व परीक्षण',
      'मॉडल URL (.gguf / .safetensors)', 'नाम से फ़िल्टर करें...', 'कुंजी', 'मान', 'ब्राउज़र में स्थानीय रूप से चलता है',
      "मल्टी व मेश", "बाहरी AI और मेश", "बाहरी AI जोड़ें", "पाइपलाइन", "AI बहस",
      "सत्र सहेजें: चालू (स्थायी)", "सत्र सहेजें: केवल टैब", "सत्र सहेजें: बंद (केवल RAM)", "फ़ाइलें संलग्न करें (छवि / दस्तावेज़ / WAV)", "पठनीय: दस्तावेज़ | छवि: mmproj लोड करें | WAV: केवल मेटा/मेल", "Vision mmproj लोड करें", "उन्नत सेटिंग्स (टोकन / तापमान / Top-K / Top-P / रिपीट / सीड)"
    ],
    id: [
      'Runner LLM lokal JS murni tanpa dependensi (.gguf / .safetensors)', 'Editor', 'Sematkan', 'Kembali ke Chat', 'Muat Model', 'Chat', 'Inspektor', 'Kode Semat',
      'Muat URL', 'Pilih File', 'Kirim', 'Hentikan', 'Bersihkan', 'Salin', 'Jalankan', 'Buka File', 'Urungkan', 'Ulangi',
      'Pulihkan Asli', 'Simpan Asli', 'Pulihkan Cadangan', 'Terapkan', 'Kuantisasi Ulang', 'Hapus Lapisan', 'Gabung', 'Simpan .gguf', 'Simpan .safetensors', 'Uji Inferensi',
      'Pesan', 'Token Maks', 'Suhu', 'Top-K', 'Seed', 'Belum dimuat', 'Siap', 'Memuat...',
      'Editor Model NanoJSLLM', 'Cadangan Asli', 'Buka', 'Tensor', 'Metadata', 'Tensor Terpilih', 'Kuantisasi & Lapisan', 'Gabung Model', 'Ekspor & Uji',
      'URL model (.gguf / .safetensors)', 'Filter nama...', 'Kunci', 'Nilai', 'Berjalan lokal di browser',
      "Multi & Mesh", "AI Eksternal & Mesh", "Tambah AI", "Pipeline", "Debat AI",
      "Simpan Sesi: ON (Persisten)", "Simpan Sesi: Tab Saja", "Simpan Sesi: OFF (RAM Saja)", "Lampirkan File (Gambar / Dok / WAV)", "Terbaca: Dok | Gambar: muat mmproj | WAV: meta/mel saja", "Muat Vision mmproj", "Lanjutan (Token / Suhu / Top-K / Top-P / Rep / Seed)"
    ],
    vi: [
      'Trình chạy LLM cục bộ bằng JS thuần không phụ thuộc (.gguf / .safetensors)', 'Trình sửa', 'Nhúng', 'Về trò chuyện', 'Tải mô hình', 'Trò chuyện', 'Kiểm tra', 'Mã nhúng',
      'Tải URL', 'Chọn tệp', 'Gửi', 'Dừng', 'Xóa', 'Sao chép', 'Chạy', 'Mở tệp', 'Hoàn tác', 'Làm lại',
      'Khôi phục bản gốc', 'Lưu bản gốc', 'Khôi phục sao lưu', 'Áp dụng', 'Lượng tử hóa lại', 'Xóa tầng', 'Hợp nhất', 'Lưu .gguf', 'Lưu .safetensors', 'Kiểm thử',
      'Tin nhắn', 'Token tối đa', 'Nhiệt độ', 'Top-K', 'Hạt giống', 'Chưa tải', 'Sẵn sàng', 'Đang tải...',
      'Trình sửa mô hình NanoJSLLM', 'Sao lưu bản gốc', 'Mở', 'Tensor', 'Siêu dữ liệu', 'Tensor đã chọn', 'Lượng tử & Tầng', 'Hợp nhất mô hình', 'Xuất & Kiểm thử',
      'URL mô hình (.gguf / .safetensors)', 'Lọc theo tên...', 'Khóa', 'Giá trị', 'Chạy cục bộ trong trình duyệt',
      "Đa mô hình", "AI ngoài & Liên kết", "Thêm AI ngoài", "Chạy chuỗi", "Thảo luận AI",
      "Giữ phiên: BẬT (Lưu lâu dài)", "Giữ phiên: Chỉ thẻ này", "Giữ phiên: TẮT (Chỉ RAM)", "Đính kèm tệp (Ảnh / Tài liệu / WAV)", "Đọc được: Tài liệu | Ảnh: tải mmproj | WAV: chỉ meta/mel", "Tải Vision mmproj", "Nâng cao (Token / Nhiệt độ / Top-K / Top-P / Lặp / Seed)"
    ],
    th: [
      'รัน LLM ในเบราว์เซอร์ด้วย JS ล้วนไร้ไลบรารี (.gguf / .safetensors)', 'แก้ไขโมเดล', 'ฝังหน้าเว็บ', 'กลับไปแชต', 'โหลดโมเดล', 'แชต', 'ตรวจสอบ', 'โค้ดฝังเว็บ',
      'โหลด URL', 'เลือกไฟล์', 'ส่ง', 'หยุด', 'ล้าง', 'คัดลอก', 'รัน', 'เปิดไฟล์', 'เลิกทำ', 'ทำซ้ำ',
      'คืนค่าต้นฉบับ', 'บันทึกต้นฉบับ', 'กู้คืนสำรอง', 'ใช้ค่า', 'ควอนไทซ์ใหม่', 'ลบเลเยอร์', 'ผสาน', 'บันทึก .gguf', 'บันทึก .safetensors', 'ทดสอบ',
      'ข้อความ', 'โทเค็นสูงสุด', 'Temperature', 'Top-K', 'Seed', 'ยังไม่โหลด', 'พร้อมใช้งาน', 'กำลังโหลด...',
      'ตัวแก้ไขโมเดล NanoJSLLM', 'สำรองไฟล์ต้นฉบับ', 'เปิด', 'เทนเซอร์', 'เมตาดาต้า', 'เทนเซอร์ที่เลือก', 'ควอนไทซ์และเลเยอร์', 'ผสานโมเดล', 'ส่งออกและทดสอบ',
      'URL โมเดล (.gguf / .safetensors)', 'กรองตามชื่อ...', 'คีย์', 'ค่า', 'ทำงานในเบราว์เซอร์แบบออฟไลน์',
      "หลายโมเดล", "AI ภายนอกและการเชื่อมโยง", "เพิ่ม AI ภายนอก", "รันต่อเนื่อง", "ให้ AI คุยกัน",
      "เก็บเซสชัน: เปิด (ถาวร)", "เก็บเซสชัน: เฉพาะแท็บนี้", "เก็บเซสชัน: ปิด (RAM เท่านั้น)", "แนบไฟล์ (ภาพ / เอกสาร / WAV)", "อ่านได้: เอกสาร | ภาพ: โหลด mmproj | WAV: เมตา/เมลเท่านั้น", "โหลด Vision mmproj", "ตั้งค่าขั้นสูง (โทเค็น / อุณหภูมิ / Top-K / Top-P / Rep / Seed)"
    ],
    tr: [
      'Bağımlılıksız saf JS yerel LLM çalıştırıcı (.gguf / .safetensors)', 'Düzenleyici', 'Göm', 'Sohbete Dön', 'Model Yükle', 'Sohbet', 'Denetçi', 'Gömme Kodu',
      'URL Yükle', 'Dosya Seç', 'Gönder', 'Durdur', 'Temizle', 'Kopyala', 'Çalıştır', 'Dosya Aç', 'Geri Al', 'Yinele',
      'Orijinale Dön', 'Orijinali Kaydet', 'Yedekten Yükle', 'Uygula', 'Yeniden Nicemle', 'Katman Sil', 'Birleştir', '.gguf Kaydet', '.safetensors Kaydet', 'Test Et',
      'Mesaj', 'Maks Token', 'Sıcaklık', 'Top-K', 'Tohum', 'Yüklenmedi', 'Hazır', 'Yükleniyor...',
      'NanoJSLLM Model Düzenleyici', 'Orijinal Yedek', 'Aç', 'Tensörler', 'Üstveri', 'Seçili Tensör', 'Nicemleme & Katman', 'Model Birleştir', 'Dışa Aktar & Test',
      'Model URL (.gguf / .safetensors)', 'Ada göre filtrele...', 'Anahtar', 'Değer', 'Tarayıcıda yerel çalışır',
      "Çoklu & Ağ", "Harici YZ ve Ağ", "Harici YZ Ekle", "Sıralı Çalıştır", "YZ Tartışması",
      "Oturumu Koru: AÇIK (Kalıcı)", "Oturumu Koru: Yalnızca Sekme", "Oturumu Koru: KAPALI (Yalnızca RAM)", "Dosya Ekle (Görsel / Belge / WAV)", "Okunabilir: Belgeler | Görsel: mmproj yükle | WAV: yalnızca meta/mel", "Vision mmproj Yükle", "Gelişmiş (Token / Sıcaklık / Top-K / Top-P / Tekrar / Tohum)"
    ],
    nl: [
      'Lokale LLM in pure JS zonder afhankelijkheden (.gguf / .safetensors)', 'Editor', 'Insluiten', 'Terug naar chat', 'Model laden', 'Chat', 'Inspecteur', 'Embedcode',
      'URL laden', 'Bestand kiezen', 'Verzenden', 'Stop', 'Wissen', 'Kopiëren', 'Uitvoeren', 'Bestand openen', 'Ongedaan maken', 'Opnieuw',
      'Origineel herstellen', 'Origineel opslaan', 'Back-up laden', 'Toepassen', 'Herquantiseren', 'Laag verwijderen', 'Samenvoegen', 'Opslaan als .gguf', 'Opslaan als .safetensors', 'Testen',
      'Bericht', 'Max tokens', 'Temperatuur', 'Top-K', 'Seed', 'Niet geladen', 'Gereed', 'Laden...',
      'NanoJSLLM Model-editor', 'Originele back-up', 'Openen', 'Tensoren', 'Metadata', 'Geselecteerde tensor', 'Quantisatie & lagen', 'Modellen mengen', 'Exporteren & testen',
      'Model-URL (.gguf / .safetensors)', 'Filteren op naam...', 'Sleutel', 'Waarde', 'Draait lokaal in de browser',
      "Multi & Mesh", "Externe AI & Mesh", "AI toevoegen", "Pipeline", "AI-debat",
      "Sessie behouden: AAN (Blijvend)", "Sessie behouden: Alleen tab", "Sessie behouden: UIT (Alleen RAM)", "Bestanden bijvoegen (Beeld / Doc / WAV)", "Leesbaar: Docs | Beeld: laad mmproj | WAV: alleen meta/mel", "Vision mmproj laden", "Geavanceerd (Tokens / Temp / Top-K / Top-P / Rep / Seed)"
    ],
    pl: [
      'Lokalny LLM w czystym JS bez zależności (.gguf / .safetensors)', 'Edytor', 'Osadź', 'Powrót do czatu', 'Wczytaj model', 'Czat', 'Inspektor', 'Kod osadzania',
      'Wczytaj URL', 'Wybierz plik', 'Wyślij', 'Stop', 'Wyczyść', 'Kopiuj', 'Uruchom', 'Otwórz plik', 'Cofnij', 'Ponów',
      'Przywróć oryginał', 'Zapisz oryginał', 'Przywróć kopię', 'Zastosuj', 'Rekwantyzuj', 'Usuń warstwę', 'Połącz', 'Zapisz .gguf', 'Zapisz .safetensors', 'Testuj',
      'Wiadomość', 'Maks. tokenów', 'Temperatura', 'Top-K', 'Ziarno', 'Nie wczytano', 'Gotowe', 'Wczytywanie...',
      'Edytor modeli NanoJSLLM', 'Kopia oryginału', 'Otwórz', 'Tensory', 'Metadane', 'Wybrany tensor', 'Kwantyzacja i warstwy', 'Łączenie modeli', 'Eksport i test',
      'URL modelu (.gguf / .safetensors)', 'Filtruj po nazwie...', 'Klucz', 'Wartość', 'Działa lokalnie w przeglądarce',
      "Multi i Sieć", "Zewnętrzne AI i Sieć", "Dodaj AI", "Potok", "Debata AI",
      "Zachowaj sesję: WŁ (Trwała)", "Zachowaj sesję: Tylko karta", "Zachowaj sesję: WYŁ (Tylko RAM)", "Załącz pliki (Obraz / Dok / WAV)", "Czytelne: Doki | Obraz: wczytaj mmproj | WAV: tylko meta/mel", "Wczytaj Vision mmproj", "Zaawansowane (Tokeny / Temp / Top-K / Top-P / Rep / Ziarno)"
    ],
    uk: [
      'Локальний LLM на чистому JS без залежностей (.gguf / .safetensors)', 'Редактор', 'Вбудувати', 'До чату', 'Завантажити модель', 'Чат', 'Інспектор', 'Код вбудовування',
      'Завантажити URL', 'Вибрати файл', 'Надіслати', 'Стоп', 'Очистити', 'Копіювати', 'Запуск', 'Відкрити файл', 'Скасувати', 'Повторити',
      'Відновити оригінал', 'Зберегти оригінал', 'З резервної копії', 'Застосувати', 'Переквантувати', 'Видалити шар', 'Об’єднати', 'Зберегти .gguf', 'Зберегти .safetensors', 'Тест',
      'Повідомлення', 'Макс. токенів', 'Температура', 'Top-K', 'Сід', 'Не завантажено', 'Готово', 'Завантаження...',
      'Редактор моделей NanoJSLLM', 'Резервна копія', 'Відкрити', 'Тензори', 'Метадані', 'Вибраний тензор', 'Квантування і шари', 'Злиття моделей', 'Експорт і тест',
      'URL моделі (.gguf / .safetensors)', 'Фільтр за назвою...', 'Ключ', 'Значення', 'Працює локально у браузері',
      "Мульти і Мережа", "Зовнішній ШІ та Зв’язка", "Додати ШІ", "Конвеєр", "Дебати ШІ",
      "Сесія: УВІМК (Зберігати)", "Сесія: Лише вкладка", "Сесія: ВИМК (Лише ОЗП)", "Додати файли (Зобр. / Док / WAV)", "Читається: Док | Зобр.: завантажте mmproj | WAV: мета/mel", "Завантажити Vision mmproj", "Додатково (Токени / Темп / Top-K / Top-P / Повтор / Сід)"
    ],
    sv: [
      'Lokal LLM i ren JS utan beroenden (.gguf / .safetensors)', 'Redigerare', 'Bädda in', 'Till chatten', 'Ladda modell', 'Chatt', 'Inspektör', 'Inbäddningskod',
      'Ladda URL', 'Välj fil', 'Skicka', 'Stopp', 'Rensa', 'Kopiera', 'Kör', 'Öppna fil', 'Ångra', 'Gör om',
      'Återställ original', 'Spara original', 'Återställ säkerhetskopia', 'Verkställ', 'Omkvantisera', 'Ta bort lager', 'Slå samman', 'Spara .gguf', 'Spara .safetensors', 'Testa',
      'Meddelande', 'Max token', 'Temperatur', 'Top-K', 'Seed', 'Ej laddad', 'Redo', 'Laddar...',
      'NanoJSLLM Modellredigerare', 'Originalbackup', 'Öppna', 'Tensorer', 'Metadata', 'Vald tensor', 'Kvantisering & lager', 'Slå samman modeller', 'Export & test',
      'Modell-URL (.gguf / .safetensors)', 'Filtrera på namn...', 'Nyckel', 'Värde', 'Körs lokalt i webbläsaren',
      "Multi & Mesh", "Extern AI & Mesh", "Lägg till AI", "Pipeline", "AI-debatt",
      "Behåll session: PÅ (Beständig)", "Behåll session: Endast flik", "Behåll session: AV (Endast RAM)", "Bifoga filer (Bild / Dok / WAV)", "Läsbart: Dok | Bild: ladda mmproj | WAV: endast meta/mel", "Ladda Vision mmproj", "Avancerat (Tokens / Temp / Top-K / Top-P / Rep / Frö)"
    ],
    da: [
      'Lokal LLM i ren JS uden afhængigheder (.gguf / .safetensors)', 'Editor', 'Indlejr', 'Tilbage til chat', 'Indlæs model', 'Chat', 'Inspektør', 'Indlejringskode',
      'Indlæs URL', 'Vælg fil', 'Send', 'Stop', 'Ryd', 'Kopiér', 'Kør', 'Åbn fil', 'Fortryd', 'Gentag',
      'Gendan original', 'Gem original', 'Gendan backup', 'Anvend', 'Genkvantiser', 'Fjern lag', 'Flet', 'Gem .gguf', 'Gem .safetensors', 'Test',
      'Besked', 'Maks. tokens', 'Temperatur', 'Top-K', 'Seed', 'Ikke indlæst', 'Klar', 'Indlæser...',
      'NanoJSLLM Model-editor', 'Original backup', 'Åbn', 'Tensorer', 'Metadata', 'Valgt tensor', 'Kvantisering & lag', 'Flet modeller', 'Eksport & test',
      'Model-URL (.gguf / .safetensors)', 'Filtrer efter navn...', 'Nøgle', 'Værdi', 'Kører lokalt i browseren',
      "Multi & Mesh", "Ekstern AI & Mesh", "Tilføj AI", "Pipeline", "AI-debat",
      "Behold session: TIL (Vedvarende)", "Behold session: Kun fane", "Behold session: FRA (Kun RAM)", "Vedhæft filer (Billede / Dok / WAV)", "Læsbar: Dok | Billede: indlæs mmproj | WAV: kun meta/mel", "Indlæs Vision mmproj", "Avanceret (Tokens / Temp / Top-K / Top-P / Rep / Frø)"
    ],
    fi: [
      'Paikallinen LLM puhtaalla JS:llä ilman riippuvuuksia (.gguf / .safetensors)', 'Muokkain', 'Upota', 'Takaisin chattiin', 'Lataa malli', 'Chat', 'Tarkastaja', 'Upotuskoodi',
      'Lataa URL', 'Valitse tiedosto', 'Lähetä', 'Pysäytä', 'Tyhjennä', 'Kopioi', 'Suorita', 'Avaa tiedosto', 'Kumoa', 'Tee uudelleen',
      'Palauta alkuperäinen', 'Tallenna alkuperäinen', 'Palauta varmuuskopio', 'Käytä', 'Uudelleenkvantisoi', 'Poista kerros', 'Yhdistä', 'Tallenna .gguf', 'Tallenna .safetensors', 'Testaa',
      'Viesti', 'Maks. tokenit', 'Lämpötila', 'Top-K', 'Siemen', 'Ei ladattu', 'Valmis', 'Ladataan...',
      'NanoJSLLM Mallimuokkain', 'Alkuperäinen varmuuskopio', 'Avaa', 'Tensorit', 'Metatiedot', 'Valittu tensori', 'Kvantisointi & kerrokset', 'Yhdistä mallit', 'Vie & testaa',
      'Mallin URL (.gguf / .safetensors)', 'Suodata nimellä...', 'Avain', 'Arvo', 'Toimii paikallisesti selaimessa',
      "Monimalli", "Ulkoinen AI & Verkko", "Lisää AI", "Putki", "AI-keskustelu",
      "Säilytä istunto: PÄÄLLÄ (Pysyvä)", "Säilytä istunto: Vain välilehti", "Säilytä istunto: POIS (Vain RAM)", "Liitä tiedostoja (Kuva / Dok / WAV)", "Luettavissa: Dok | Kuva: lataa mmproj | WAV: vain meta/mel", "Lataa Vision mmproj", "Lisäasetukset (Tokenit / Lämpö / Top-K / Top-P / Toisto / Siemen)"
    ],
    nb: [
      'Lokal LLM i ren JS uten avhengigheter (.gguf / .safetensors)', 'Redigering', 'Bygg inn', 'Tilbake til chat', 'Last modell', 'Chat', 'Inspektør', 'Innbyggingskode',
      'Last URL', 'Velg fil', 'Send', 'Stopp', 'Tøm', 'Kopier', 'Kjør', 'Åpne fil', 'Angre', 'Gjør om',
      'Gjenopprett original', 'Lagre original', 'Gjenopprett sikkerhetskopi', 'Bruk', 'Rekvantiser', 'Fjern lag', 'Slå sammen', 'Lagre .gguf', 'Lagre .safetensors', 'Test',
      'Melding', 'Maks tokens', 'Temperatur', 'Top-K', 'Seed', 'Ikke lastet', 'Klar', 'Laster...',
      'NanoJSLLM Modellredigering', 'Original sikkerhetskopi', 'Åpne', 'Tensorer', 'Metadata', 'Valgt tensor', 'Kvantisering & lag', 'Slå sammen modeller', 'Eksport & test',
      'Modell-URL (.gguf / .safetensors)', 'Filtrer etter navn...', 'Nøkkel', 'Verdi', 'Kjører lokalt i nettleseren',
      "Multi & Mesh", "Ekstern AI & Mesh", "Legg til AI", "Pipeline", "AI-debatt",
      "Behold økt: PÅ (Varig)", "Behold økt: Kun fane", "Behold økt: AV (Kun RAM)", "Legg ved filer (Bilde / Dok / WAV)", "Lesbart: Dok | Bilde: last mmproj | WAV: kun meta/mel", "Last Vision mmproj", "Avansert (Tokens / Temp / Top-K / Top-P / Rep / Frø)"
    ],
    cs: [
      'Lokální LLM v čistém JS bez závislostí (.gguf / .safetensors)', 'Editor', 'Vložit', 'Zpět do chatu', 'Načíst model', 'Chat', 'Inspektor', 'Kód vložení',
      'Načíst URL', 'Vybrat soubor', 'Odeslat', 'Zastavit', 'Vymazat', 'Kopírovat', 'Spustit', 'Otevřít soubor', 'Zpět', 'Znovu',
      'Obnovit originál', 'Uložit originál', 'Obnovit zálohu', 'Použít', 'Překvantovat', 'Odebrat vrstvu', 'Sloučit', 'Uložit .gguf', 'Uložit .safetensors', 'Otestovat',
      'Zpráva', 'Max. tokenů', 'Teplota', 'Top-K', 'Seed', 'Nenačteno', 'Připraveno', 'Načítání...',
      'Editor modelů NanoJSLLM', 'Záloha originálu', 'Otevřít', 'Tenzory', 'Metadata', 'Vybraný tenzor', 'Kvantizace a vrstvy', 'Sloučení modelů', 'Export a test',
      'URL modelu (.gguf / .safetensors)', 'Filtrovat podle názvu...', 'Klíč', 'Hodnota', 'Běží lokálně v prohlížeči',
      "Multi a Síť", "Externí AI a Síť", "Přidat AI", "Pipeline", "Debata AI",
      "Uchovat relaci: ZAP (Trvale)", "Uchovat relaci: Jen karta", "Uchovat relaci: VYP (Jen RAM)", "Připojit soubory (Obrázek / Dok / WAV)", "Čitelné: Dok | Obrázek: načíst mmproj | WAV: jen meta/mel", "Načíst Vision mmproj", "Pokročilé (Tokeny / Teplota / Top-K / Top-P / Rep / Seed)"
    ],
    el: [
      'Τοπικό LLM σε καθαρή JS χωρίς εξαρτήσεις (.gguf / .safetensors)', 'Επεξεργαστής', 'Ενσωμάτωση', 'Πίσω στη συνομιλία', 'Φόρτωση μοντέλου', 'Συνομιλία', 'Επιθεωρητής', 'Κώδικας ενσωμάτωσης',
      'Φόρτωση URL', 'Επιλογή αρχείου', 'Αποστολή', 'Διακοπή', 'Καθαρισμός', 'Αντιγραφή', 'Εκτέλεση', 'Άνοιγμα αρχείου', 'Αναίρεση', 'Επανάληψη',
      'Επαναφορά αρχικού', 'Αποθήκευση αρχικού', 'Επαναφορά αντιγράφου', 'Εφαρμογή', 'Επανακβαντισμός', 'Αφαίρεση επιπέδου', 'Συγχώνευση', 'Αποθήκευση .gguf', 'Αποθήκευση .safetensors', 'Δοκιμή',
      'Μήνυμα', 'Μέγ. tokens', 'Θερμοκρασία', 'Top-K', 'Seed', 'Μη φορτωμένο', 'Έτοιμο', 'Φόρτωση...',
      'Επεξεργαστής NanoJSLLM', 'Αρχικό αντίγραφο', 'Άνοιγμα', 'Τανυστές', 'Μεταδεδομένα', 'Επιλεγμένος τανυστής', 'Κβαντισμός & επίπεδα', 'Συγχώνευση μοντέλων', 'Εξαγωγή & δοκιμή',
      'URL μοντέλου (.gguf / .safetensors)', 'Φίλτρο ονόματος...', 'Κλειδί', 'Τιμή', 'Εκτελείται τοπικά στον περιηγητή',
      "Πολλαπλά & Δίκτυο", "Εξωτερική AI & Δίκτυο", "Προσθήκη AI", "Ροή", "Συζήτηση AI",
      "Διατήρηση συνεδρίας: ΝΑΙ (Μόνιμη)", "Διατήρηση συνεδρίας: Μόνο καρτέλα", "Διατήρηση συνεδρίας: ΟΧΙ (Μόνο RAM)", "Επισύναψη (Εικόνα / Έγγραφο / WAV)", "Αναγνώσιμα: Έγγραφα | Εικόνα: φόρτωση mmproj | WAV: μόνο meta/mel", "Φόρτωση Vision mmproj", "Προχωρημένα (Tokens / Θερμ. / Top-K / Top-P / Επανάληψη / Seed)"
    ],
    he: [
      'מנוע LLM מקומי ב-JS נקי ללא תלויות (.gguf / .safetensors)', 'עורך', 'הטמעה', 'חזרה לצ׳אט', 'טעינת מודל', 'צ׳אט', 'מפקח', 'קוד הטמעה',
      'טען URL', 'בחר קובץ', 'שלח', 'עצור', 'נקה', 'העתק', 'הרץ', 'פתח קובץ', 'בטל', 'בצע שוב',
      'שחזר מקור', 'שמור מקור', 'שחזר גיבוי', 'החל', 'קוונטיזציה מחדש', 'הסר שכבה', 'מזג', 'שמור .gguf', 'שמור .safetensors', 'בדוק',
      'הודעה', 'מקס׳ טוקנים', 'טמפרטורה', 'Top-K', 'Seed', 'לא נטען', 'מוכן', 'טוען...',
      'עורך מודלים NanoJSLLM', 'גיבוי מקור', 'פתח', 'טנזורים', 'מטא-דאטה', 'טנזור נבחר', 'קוונטיזציה ושכבות', 'מיזוג מודלים', 'ייצוא ובדיקה',
      'כתובת מודל (.gguf / .safetensors)', 'סנן לפי שם...', 'מפתח', 'ערך', 'רץ מקומית בדפדפן',
      "ריבוי וקישור", "AI חיצוני וקישור", "הוסף AI", "צינור", "דיון AI",
      "שמירת הפעלה: פעיל (קבוע)", "שמירת הפעלה: לשונית בלבד", "שמירת הפעלה: כבוי (RAM בלבד)", "צרף קבצים (תמונה / מסמך / WAV)", "קריא: מסמכים | תמונה: טען mmproj | WAV: מטא/מל בלבד", "טען Vision mmproj", "מתקדם (טוקנים / טמפ׳ / Top-K / Top-P / חזרה / זרע)"
    ],
    fa: [
      'اجراکننده محلی LLM با JS خالص بدون وابستگی (.gguf / .safetensors)', 'ویرایشگر', 'جاسازی', 'بازگشت به گفتگو', 'بارگذاری مدل', 'گفتگو', 'بازرس', 'کد جاسازی',
      'بارگذاری نشانی', 'انتخاب فایل', 'ارسال', 'توقف', 'پاک‌سازی', 'کپی', 'اجرا', 'باز کردن فایل', 'واگرد', 'از نو',
      'بازیابی اصل', 'ذخیره اصل', 'بازیابی پشتیبان', 'اعمال', 'کوانتیزه‌سازی مجدد', 'حذف لایه', 'ادغام', 'ذخیره .gguf', 'ذخیره .safetensors', 'آزمایش',
      'پیام', 'حداکثر توکن', 'دما', 'Top-K', 'بذر', 'بارگذاری نشده', 'آماده', 'در حال بارگذاری...',
      'ویرایشگر مدل NanoJSLLM', 'پشتیبان اصلی', 'باز کردن', 'تنسورها', 'فراداده', 'تنسور انتخابی', 'کوانتیزه‌سازی و لایه‌ها', 'ادغام مدل‌ها', 'خروجی و آزمایش',
      'نشانی مدل (.gguf / .safetensors)', 'فیلتر با نام...', 'کلید', 'مقدار', 'اجرای محلی در مرورگر',
      "چندمدل و شبکه", "هوش مصنوعی خارجی", "افزودن AI", "خط لوله", "گفتگوی AI",
      "حفظ نشست: روشن (دائمی)", "حفظ نشست: فقط تب", "حفظ نشست: خاموش (فقط RAM)", "پیوست فایل (تصویر / سند / WAV)", "قابل خواندن: اسناد | تصویر: بارگذاری mmproj | WAV: فقط فراداده/مل", "بارگذاری Vision mmproj", "پیشرفته (توکن / دما / Top-K / Top-P / تکرار / بذر)"
    ],
    ro: [
      'Motor LLM local în JS pur fără dependențe (.gguf / .safetensors)', 'Editor', 'Încorporare', 'Înapoi la chat', 'Încarcă model', 'Chat', 'Inspector', 'Cod încorporare',
      'Încarcă URL', 'Alege fișier', 'Trimite', 'Oprește', 'Curăță', 'Copiază', 'Rulează', 'Deschide fișier', 'Anulează', 'Refă',
      'Restaurează originalul', 'Salvează originalul', 'Restaurează backup', 'Aplică', 'Recuantizează', 'Elimină strat', 'Îmbină', 'Salvează .gguf', 'Salvează .safetensors', 'Testează',
      'Mesaj', 'Tokeni max.', 'Temperatură', 'Top-K', 'Seed', 'Neîncărcat', 'Gata', 'Se încarcă...',
      'Editor modele NanoJSLLM', 'Backup original', 'Deschide', 'Tensori', 'Metadate', 'Tensor selectat', 'Cuantizare & straturi', 'Îmbinare modele', 'Export & test',
      'URL model (.gguf / .safetensors)', 'Filtrează după nume...', 'Cheie', 'Valoare', 'Rulează local în browser',
      "Multi & Rețea", "AI Extern și Rețea", "Adaugă AI", "Pipeline", "Dezbatere AI",
      "Păstrează sesiunea: PORNIT (Persistent)", "Păstrează sesiunea: Doar filă", "Păstrează sesiunea: OPRIT (Doar RAM)", "Atașează fișiere (Imagine / Doc / WAV)", "Lizibil: Doc | Imagine: încarcă mmproj | WAV: doar meta/mel", "Încarcă Vision mmproj", "Avansat (Tokeni / Temp / Top-K / Top-P / Rep / Seed)"
    ],
    hu: [
      'Helyi LLM tiszta JS-ben függőségek nélkül (.gguf / .safetensors)', 'Szerkesztő', 'Beágyazás', 'Vissza a chathez', 'Modell betöltése', 'Chat', 'Vizsgáló', 'Beágyazó kód',
      'URL betöltése', 'Fájl kiválasztása', 'Küldés', 'Leállítás', 'Törlés', 'Másolás', 'Futtatás', 'Fájl megnyitása', 'Visszavonás', 'Újra',
      'Eredeti visszaállítása', 'Eredeti mentése', 'Mentés visszaállítása', 'Alkalmaz', 'Újrakvantálás', 'Réteg törlése', 'Összevonás', 'Mentés .gguf', 'Mentés .safetensors', 'Teszt',
      'Üzenet', 'Max. token', 'Hőmérséklet', 'Top-K', 'Seed', 'Nincs betöltve', 'Kész', 'Betöltés...',
      'NanoJSLLM Modellszerkesztő', 'Eredeti biztonsági mentés', 'Megnyitás', 'Tenzorok', 'Metaadatok', 'Kijelölt tenzor', 'Kvantálás és rétegek', 'Modellek összevonása', 'Export és teszt',
      'Modell URL (.gguf / .safetensors)', 'Szűrés név szerint...', 'Kulcs', 'Érték', 'Helyben fut a böngészőben',
      "Multi és Háló", "Külső AI és Háló", "AI hozzáadása", "Folyamat", "AI vita",
      "Munkamenet: BE (Tartós)", "Munkamenet: Csak lap", "Munkamenet: KI (Csak RAM)", "Fájlok csatolása (Kép / Dok / WAV)", "Olvasható: Dok | Kép: mmproj betöltése | WAV: csak meta/mel", "Vision mmproj betöltése", "Speciális (Tokenek / Hőm. / Top-K / Top-P / Ism. / Mag)"
    ]
  };

  const _EXTRA_KEYS = ['btnVoice', 'btnMicRec', 'btnCam', 'lblAutoSend', 'lblTts', 'btnCamSnap', 'btnCamSend', 'btnCamSwitch', 'btnCamLive', 'btnCamClose', 'secCouncil', 'btnCouncil'];
  const _EXTRA_D = {
    ja: ['音声入力', 'マイク録音(WAV)', 'カメラ', '発話後に自動送信', '音声読み上げ', '撮影して添付', '撮影して即送信', 'カメラ切替', 'リアルタイム読取', '閉じる', 'モデル会議・配置・まとめ役・ハルシネーション防止', '会議議論を開始 (まとめ役＋検証)'],
    en: ['Voice Input', 'Mic Record (WAV)', 'Camera', 'Auto-send on speech', 'Read Aloud (TTS)', 'Snap & Attach', 'Snap & Send', 'Switch Camera', 'Live Vision', 'Close', 'Model Council, Seating, Moderator & Anti-Hallucination', 'Start Council Debate (Moderator + Verify)'],
    'zh-CN': ['语音输入', '麦克风录音(WAV)', '摄像头', '说完自动发送', '语音朗读', '拍照附加', '拍照并发送', '切换摄像头', '实时视觉', '关闭', '多模型会议・席位布局・主持人・防幻觉验证', '开始模型会议 (主持+防幻觉)'],
    'zh-TW': ['語音輸入', '麥克風錄音(WAV)', '攝影機', '說完自動傳送', '語音朗讀', '拍照附加', '拍照並傳送', '切換鏡頭', '即時視覺', '關閉', '多模型會議・席位配置・主持人・防幻覺驗證', '開始模型會議 (主持+防幻覺)'],
    ko: ['음성 입력', '마이크 녹음(WAV)', '카메라', '발화 후 자동 전송', '음성 읽기', '촬영 후 첨부', '촬영 후 전송', '카메라 전환', '실시간 읽기', '닫기', '모델 회의·좌석 배치·진행자·환각 방지', '모델 회의 시작 (진행자+검증)'],
    es: ['Voz', 'Grabar (WAV)', 'Cámara', 'Autoenviar voz', 'Leer en voz alta', 'Capturar', 'Capturar y enviar', 'Cambiar cámara', 'Visión en vivo', 'Cerrar', 'Consejo de Modelos, Asientos, Moderador y Antialucinación', 'Iniciar debate del consejo'],
    fr: ['Voix', 'Enregistrer (WAV)', 'Caméra', 'Envoi auto vocal', 'Lecture vocale', 'Capturer', 'Capturer & envoyer', 'Changer caméra', 'Vision directe', 'Fermer', 'Conseil de modèles, Placement, Modérateur & Anti-hallucination', 'Lancer le débat du conseil'],
    de: ['Sprache', 'Aufnahme (WAV)', 'Kamera', 'Auto-Senden', 'Vorlesen (TTS)', 'Foto anhängen', 'Foto senden', 'Kamera wechseln', 'Live-Vision', 'Schließen', 'Modellrat, Sitzordnung, Moderator & Anti-Halluzination', 'Ratsdebatte starten'],
    it: ['Voce', 'Registra (WAV)', 'Fotocamera', 'Invio auto voce', 'Leggi ad alta voce', 'Scatta e allega', 'Scatta e invia', 'Cambia camera', 'Visione live', 'Chiudi', 'Consiglio Modelli, Posti, Moderatore e Anti-allucinazione', 'Avvia dibattito del consiglio'],
    pt: ['Voz', 'Gravar (WAV)', 'Câmera', 'Envio auto voz', 'Ler em voz alta', 'Capturar', 'Capturar e enviar', 'Trocar câmera', 'Visão ao vivo', 'Fechar', 'Conselho de Modelos, Assentos, Moderador e Anti-alucinação', 'Iniciar debate do conselho'],
    ru: ['Голос', 'Запись (WAV)', 'Камера', 'Автоотправка', 'Озвучка (TTS)', 'Снять', 'Снять и отправить', 'Сменить камеру', 'Live-зрение', 'Закрыть', 'Совет моделей, рассадка, модератор и защита от галлюцинаций', 'Начать совет моделей'],
    ar: ['إدخال صوتي', 'تسجيل (WAV)', 'الكاميرا', 'إرسال تلقائي', 'قراءة صوتية', 'التقاط وإرفاق', 'التقاط وإرسال', 'تبديل الكاميرا', 'رؤية مباشرة', 'إغلاق', 'مجلس النماذج وتوزيع المقاعد والمنسق ومنع الهلوسة', 'بدء نقاش المجلس'],
    hi: ['वॉइस इनपुट', 'माइक रिकॉर्ड (WAV)', 'कैमरा', 'ऑटो-सेंड', 'बोलकर सुनाएं', 'फोटो जोड़ें', 'फोटो भेजें', 'कैमरा बदलें', 'लाइव विज़न', 'बंद करें', 'मॉडल परिषद, बैठक, मॉडरेटर और एंटी-हैलुसिनेशन', 'परिषद चर्चा शुरू करें'],
    id: ['Suara', 'Rekam (WAV)', 'Kamera', 'Kirim otomatis', 'Bacakan (TTS)', 'Ambil & Lampirkan', 'Ambil & Kirim', 'Ganti Kamera', 'Visi Langsung', 'Tutup', 'Dewan Model, Posisi, Moderator & Anti-Halusinasi', 'Mulai Debat Dewan'],
    vi: ['Giọng nói', 'Ghi âm (WAV)', 'Camera', 'Tự động gửi', 'Đọc to (TTS)', 'Chụp & Đính kèm', 'Chụp & Gửi', 'Đổi camera', 'Thị giác trực tiếp', 'Đóng', 'Hội đồng mô hình, Bố trí, Điều phối & Chống ảo giác', 'Bắt đầu thảo luận hội đồng'],
    th: ['เสียง', 'อัดเสียง (WAV)', 'กล้อง', 'ส่งอัตโนมัติ', 'อ่านออกเสียง', 'ถ่ายและแนบ', 'ถ่ายและส่ง', 'สลับกล้อง', 'ภาพสด', 'ปิด', 'สภาโมเดล การจัดที่นั่ง ผู้สรุป และป้องกันภาพหลอน', 'เริ่มการประชุมโมเดล'],
    tr: ['Ses Girişi', 'Kayıt (WAV)', 'Kamera', 'Otomatik gönder', 'Sesli Oku (TTS)', 'Çek ve Ekle', 'Çek ve Gönder', 'Kamera Değiştir', 'Canlı Görüntü', 'Kapat', 'Model Konseyi, Oturma Düzeni, Moderatör ve Halüsinasyon Önleme', 'Konsey Tartışmasını Başlat'],
    nl: ['Spraak', 'Opnemen (WAV)', 'Camera', 'Auto-verzenden', 'Voorlezen (TTS)', 'Vastleggen', 'Vastleggen & sturen', 'Camera wisselen', 'Live-visie', 'Sluiten', 'Modelraad, Indeling, Moderator & Anti-hallucinatie', 'Start raadsdebat'],
    pl: ['Głos', 'Nagraj (WAV)', 'Kamera', 'Auto-wysyłanie', 'Czytaj na głos', 'Zrób zdjęcie', 'Zrób i wyślij', 'Zmień kamerę', 'Podgląd na żywo', 'Zamknij', 'Rada Modeli, Układ, Moderator i Antyhalucynacja', 'Rozpocznij debatę rady'],
    uk: ['Голос', 'Запис (WAV)', 'Камера', 'Автовідправка', 'Озвучення (TTS)', 'Зняти', 'Зняти й надіслати', 'Змінити камеру', 'Живий зір', 'Закрити', 'Рада моделей, розсадка, модератор і захист від галюцинацій', 'Почати раду моделей'],
    sv: ['Röst', 'Spela in (WAV)', 'Kamera', 'Skicka auto', 'Läs upp (TTS)', 'Fota & bifoga', 'Fota & skicka', 'Byt kamera', 'Live-syn', 'Stäng', 'Modellråd, Placering, Moderator & Anti-hallucination', 'Starta rådsdebatt'],
    da: ['Stemme', 'Optag (WAV)', 'Kamera', 'Auto-send', 'Læs højt (TTS)', 'Tag & vedhæft', 'Tag & send', 'Skift kamera', 'Live-syn', 'Luk', 'Modelråd, Placering, Moderator & Anti-hallucination', 'Start rådsdebat'],
    fi: ['Puhe', 'Tallenna (WAV)', 'Kamera', 'Automaattilähetys', 'Lue ääneen (TTS)', 'Ota & liitä', 'Ota & lähetä', 'Vaihda kamera', 'Live-näkö', 'Sulje', 'Mallineuvosto, Sijoittelu, Moderaattori & Hallusinaation esto', 'Aloita neuvostokeskustelu'],
    nb: ['Stemme', 'Ta opp (WAV)', 'Kamera', 'Auto-send', 'Les høyt (TTS)', 'Ta & legg ved', 'Ta & send', 'Bytt kamera', 'Live-syn', 'Lukk', 'Modellråd, Plassering, Moderator & Anti-hallusinasjon', 'Start rådsdebatt'],
    cs: ['Hlas', 'Nahrát (WAV)', 'Kamera', 'Auto-odeslat', 'Číst nahlas', 'Vyfotit', 'Vyfotit a poslat', 'Přepnout kameru', 'Živé vidění', 'Zavřít', 'Rada modelů, Rozmístění, Moderátor a Antihalucinace', 'Zahájit debatu rady'],
    el: ['Φωνή', 'Εγγραφή (WAV)', 'Κάμερα', 'Αυτόματη αποστολή', 'Ανάγνωση (TTS)', 'Λήψη & επισύναψη', 'Λήψη & αποστολή', 'Αλλαγή κάμερας', 'Ζωντανή όραση', 'Κλείσιμο', 'Συμβούλιο Μοντέλων, Διάταξη, Συντονιστής & Αντι-ψευδαίσθηση', 'Έναρξη συζήτησης συμβουλίου'],
    he: ['קול', 'הקלטה (WAV)', 'מצלמה', 'שליחה אוטומטית', 'הקראה (TTS)', 'צלם וצרף', 'צלם ושלח', 'החלף מצלמה', 'ראייה חיה', 'סגור', 'מועצת מודלים, סידור, מנחה ומניעת הזיות', 'התחל דיון מועצה'],
    fa: ['ورودی صوتی', 'ضبط (WAV)', 'دوربین', 'ارسال خودکار', 'خواندن صوتی', 'عکس و پیوست', 'عکس و ارسال', 'تغییر دوربین', 'بینایی زنده', 'بستن', 'شورای مدل‌ها، چیدمان، مدیر و جلوگیری از توهم', 'شروع بحث شورا'],
    ro: ['Voce', 'Înregistrare (WAV)', 'Cameră', 'Trimitere auto', 'Citire vocală', 'Captează', 'Captează și trimite', 'Schimbă camera', 'Viziune live', 'Închide', 'Consiliu Modele, Așezare, Moderator și Anti-halucinație', 'Pornește dezbaterea consiliului'],
    hu: ['Hang', 'Felvétel (WAV)', 'Kamera', 'Auto-küldés', 'Felolvasás (TTS)', 'Fotó csatolása', 'Fotó küldése', 'Kamera váltás', 'Élő látás', 'Bezárás', 'Modelltanács, Ülésrend, Moderátor és Hallucináció-ellenőrzés', 'Tanácsi vita indítása']
  };
  for (let i = 0; i < _EXTRA_KEYS.length; i++) KEYS.push(_EXTRA_KEYS[i]);
  for (const lc of Object.keys(D)) {
    const ext = _EXTRA_D[lc] || _EXTRA_D.en;
    for (let i = 0; i < ext.length; i++) D[lc].push(ext[i]);
  }

  const _UI_KEYS = [
    'hwMeasuring', 'btnTryPreset', 'defaultPrompt', 'hintCtrlEnter', 'optScriptInline', 'optScriptFloat', 'optIframe',
    'dropMain', 'btnSetQ8', 'optSlerp', 'optLinear', 'optTies', 'optDare', 'lblAlpha', 'dropMerge', 'secLora', 'btnLoraRun', 'btnLens', 'hintLora',
    'multiTitle', 'multiSub', 'secProfile', 'lblMemUsed', 'secMount', 'btnPickMulti', 'btnMountBoth', 'btnClearAll', 'dropMulti',
    'thVId', 'thState', 'thSize', 'thBackend', 'thPageIn', 'thAction',
    'lblProvider', 'optOpenAI', 'lblNodeId', 'phNodeId', 'lblModelName', 'phModelName', 'lblEndpoint', 'phEndpoint', 'phApiKey', 'lblExtNodes',
    'secCompare', 'lblQuota', 'btnRunAll',
    'lblLayout', 'optRoundtable', 'optPanel', 'optAdversarial', 'optPyramid', 'lblRounds', 'btnSyncSeats', 'lblSeatMap', 'lblRoleAssign', 'lblCouncilCtx', 'phCouncilCtx',
    'embedTitle'
  ];
  const _UI_D = {
    ja: [
      '環境を計測中...', 'まずは試す: js-nano Q4_0', 'Windowsで開いているポートを確認したい', '(Ctrl+Enter で送信)', '1行スクリプト (embed-kit.js / インライン)', '1行スクリプト (embed-kit.js / 右下フローティング)', '素の iframe',
      '.gguf / .safetensors をここへドラッグ＆ドロップ', 'js-nano Q8_0 をセット', 'SLERP (滑らか)', 'Linear (線形)', 'TIES (符号衝突解消)', 'DARE (間引き再スケール)', '比率α', '2つ目の .gguf / .safetensors をここへドロップ', 'ブラウザ内 LoRA 追加学習 (In-Browser Fine-Tuning)', '追加学習を実行', 'Logit Lens解析', 'Q: / A: 形式で貼って「追加学習を実行」すると、その場で LoRA 逆伝播＋マージを実行します',
      'NanoJSLLM マルチロード・仮想化', 'RAM / GPU 容量に応じた複数モデル同時読込・仮想ページング（LRU自動退避）・並列比較', '端末プロファイル & メモリ予算', '使用中: 0 MB', '仮想マウント & マルチロード', '複数ファイルを追加', 'js-nano Q4_0 + Q8_0 を同時マウント', 'すべて解放', '複数の .gguf / .safetensors ファイルをここへまとめてドロップ',
      '仮想ID', '状態', 'サイズ目安', 'バックエンド', 'ページイン回数', '操作',
      'プロバイダ', 'OpenAI / 互換API', 'ノードID', '例: ext-1', 'モデル名', '例: gpt-4o-mini / llama3.2', 'エンドポイントURL', '省略時は各プロバイダの標準URL', 'ブラウザのメモリ内のみに保持', '外部AIノード: 0 件',
      '一斉比較・リレー・AI討論 (Broadcast / Pipeline / Debate)', 'テナントクォータ', '一斉比較',
      '配置レイアウト', '円卓 (Roundtable: まとめ役中央)', 'パネル (Panel: 横並び＋まとめ役)', '対論 (Adversarial: 賛否対峙)', '階層検証 (Pyramid: 専門→検証→まとめ役)', '議論ラウンド', '座席を同期', '座席配置マップ（役割: 提案 / 反論検証 / 事実確認 / 専門 / まとめ役）', '役割アサイン', '根拠資料・参照コンテキスト（省略可：入力するとハルシネーション検出・根拠照合を厳格化）', '例: 会議コード: LIMA-72。開催日は2026年5月10日。',
      'NanoJSLLM 埋込版'
    ],
    en: [
      'Measuring hardware...', 'Try now: js-nano Q4_0', 'How do I check open ports on Windows?', '(Ctrl+Enter to send)', '1-line script (embed-kit.js / inline)', '1-line script (embed-kit.js / floating)', 'Plain iframe',
      'Drag & drop .gguf / .safetensors here', 'Load js-nano Q8_0', 'SLERP (Smooth)', 'Linear', 'TIES (Resolve sign conflicts)', 'DARE (Drop & rescale)', 'Ratio α', 'Drop 2nd .gguf / .safetensors here', 'In-Browser LoRA Fine-Tuning', 'Run LoRA Fine-Tuning', 'Logit Lens', 'Paste Q: / A: pairs and run in-browser LoRA backprop + merge',
      'NanoJSLLM Multi-Load & Virtualization', 'Multi-model loading, virtual LRU paging & parallel comparison', 'Device Profile & Memory Budget', 'Used: 0 MB', 'Virtual Mount & Multi-Load', 'Add Multiple Files', 'Mount js-nano Q4_0 + Q8_0', 'Unload All', 'Drop multiple .gguf / .safetensors files here',
      'Virtual ID', 'State', 'Est. Size', 'Backend', 'Page-Ins', 'Actions',
      'Provider', 'OpenAI / Compatible API', 'Node ID', 'e.g. ext-1', 'Model Name', 'e.g. gpt-4o-mini / llama3.2', 'Endpoint URL', 'Default provider URL if blank', 'Kept in browser memory only', 'External AI nodes: 0',
      'Broadcast, Pipeline & AI Debate', 'Tenant Quota', 'Broadcast All',
      'Seating Layout', 'Roundtable (Moderator center)', 'Panel (Row + Moderator)', 'Adversarial (Opposing sides)', 'Pyramid (Specialist -> Critic -> Moderator)', 'Debate Rounds', 'Sync Seats', 'Seating Map (Roles: Proposer / Critic / Fact-Checker / Specialist / Moderator)', 'Role Assignment', 'Reference Context (optional: enables strict anti-hallucination grounding)', 'e.g. Meeting code: LIMA-72. Date: May 10, 2026.',
      'NanoJSLLM Embed'
    ],
    'zh-CN': [
      '正在检测硬件...', '立即试用: js-nano Q4_0', '如何在 Windows 上查看开放端口？', '(Ctrl+Enter 发送)', '单行脚本 (embed-kit.js / 内联)', '单行脚本 (embed-kit.js / 右下悬浮)', '原生 iframe',
      '将 .gguf / .safetensors 拖放到此处', '加载 js-nano Q8_0', 'SLERP (平滑)', 'Linear (线性)', 'TIES (消除符号冲突)', 'DARE (随机丢弃重缩放)', '比例 α', '将第2个 .gguf / .safetensors 拖放到此处', '浏览器内 LoRA 微调', '运行 LoRA 微调', 'Logit Lens 分析', '粘贴 Q: / A: 对并立即执行浏览器内 LoRA 反向传播与合并',
      'NanoJSLLM 多模型加载与虚拟化', '基于内存/GPU 预算的多模型同时加载、LRU 虚拟分页与并行对比', '设备配置与内存预算', '已用: 0 MB', '虚拟挂载与多模型加载', '添加多个文件', '同时挂载 js-nano Q4_0 + Q8_0', '全部释放', '将多个 .gguf / .safetensors 文件拖放到此处',
      '虚拟ID', '状态', '预估大小', '后端', '换入次数', '操作',
      '提供商', 'OpenAI / 兼容 API', '节点ID', '例: ext-1', '模型名', '例: gpt-4o-mini / llama3.2', '端点 URL', '留空则使用默认 URL', '仅保存在浏览器内存中', '外部 AI 节点: 0',
      '并发对比・流水线・AI 讨论', '租户配额', '并发对比',
      '席位布局', '圆桌 (主持人居中)', '面板 (横排+主持人)', '对抗辩论 (正反方)', '金字塔 (专家→验证→主持人)', '讨论轮数', '同步席位', '席位分布图 (提案 / 反驳 / 事实核查 / 专家 / 主持人)', '角色分配', '参考依据上下文 (可选：开启严格防幻觉核验)', '例: 会议代码: LIMA-72。日期: 2026年5月10日。',
      'NanoJSLLM 嵌入版'
    ],
    'zh-TW': [
      '正在偵測硬體...', '立即試用: js-nano Q4_0', '如何在 Windows 上檢查開啟的連接埠？', '(Ctrl+Enter 傳送)', '單行腳本 (embed-kit.js / 內嵌)', '單行腳本 (embed-kit.js / 右下浮動)', '原生 iframe',
      '將 .gguf / .safetensors 拖放到此處', '載入 js-nano Q8_0', 'SLERP (平滑)', 'Linear (線性)', 'TIES (消除符號衝突)', 'DARE (隨機丟棄重縮放)', '比例 α', '將第2個 .gguf / .safetensors 拖放到此處', '瀏覽器內 LoRA 微調', '執行 LoRA 微調', 'Logit Lens 分析', '貼上 Q: / A: 對話並執行瀏覽器內 LoRA 反向傳播與合併',
      'NanoJSLLM 多模型載入與虛擬化', '依記憶體/GPU 預算同時載入多模型、LRU 虛擬分頁與並行比較', '裝置設定與記憶體預算', '已用: 0 MB', '虛擬掛載與多模型載入', '新增多個檔案', '同時掛載 js-nano Q4_0 + Q8_0', '全部釋放', '將多個 .gguf / .safetensors 檔案拖放到此處',
      '虛擬ID', '狀態', '預估大小', '後端', '換入次數', '操作',
      '供應商', 'OpenAI / 相容 API', '節點ID', '例: ext-1', '模型名稱', '例: gpt-4o-mini / llama3.2', '端點 URL', '留空則使用預設 URL', '僅保留於瀏覽器記憶體中', '外部 AI 節點: 0',
      '並行比較・管線・AI 討論', '租戶配額', '並行比較',
      '席位配置', '圓桌 (主持人居中)', '面板 (橫排+主持人)', '對抗辯論 (正反方)', '金字塔 (專家→驗證→主持人)', '討論輪數', '同步席位', '席位配置圖 (提案 / 反駁 / 事實查核 / 專家 / 主持人)', '角色指派', '參考依據上下文 (選填：啟用嚴格防幻覺核驗)', '例: 會議代碼: LIMA-72。日期: 2026年5月10日。',
      'NanoJSLLM 嵌入版'
    ],
    ko: [
      '하드웨어 측정 중...', '바로 체험: js-nano Q4_0', 'Windows에서 열려 있는 포트를 확인하는 방법은?', '(Ctrl+Enter로 전송)', '1줄 스크립트 (embed-kit.js / 인라인)', '1줄 스크립트 (embed-kit.js / 플로팅)', '기본 iframe',
      '.gguf / .safetensors 파일을 여기로 드래그 앤 드롭', 'js-nano Q8_0 설정', 'SLERP (부드러움)', 'Linear (선형)', 'TIES (부호 충돌 해소)', 'DARE (드롭 및 재스케일)', '비율 α', '두 번째 .gguf / .safetensors 드롭', '브라우저 내 LoRA 미세조정', 'LoRA 학습 실행', 'Logit Lens 분석', 'Q: / A: 형식으로 입력 후 브라우저 내 LoRA 역전파+병합 실행',
      'NanoJSLLM 멀티로드 및 가상화', 'RAM/GPU 예산 기반 다중 모델 동시 로드·LRU 가상 페이징·병렬 비교', '기기 프로파일 및 메모리 예산', '사용 중: 0 MB', '가상 마운트 및 멀티로드', '여러 파일 추가', 'js-nano Q4_0 + Q8_0 동시 마운트', '모두 해제', '여러 .gguf / .safetensors 파일을 여기로 드롭',
      '가상ID', '상태', '예상 크기', '백엔드', '페이지인 횟수', '작업',
      '공급자', 'OpenAI / 호환 API', '노드ID', '예: ext-1', '모델명', '예: gpt-4o-mini / llama3.2', '엔드포인트 URL', '비워두면 기본 URL 사용', '브라우저 메모리에만 보관', '외부 AI 노드: 0',
      '일괄 비교·파이프라인·AI 토론', '테넌트 할당량', '일괄 비교',
      '좌석 배치', '원탁 (진행자 중앙)', '패널 (가로+진행자)', '대립 토론 (찬반 대치)', '피라미드 (전문→검증→진행자)', '토론 라운드', '좌석 동기화', '좌석 배치도 (제안 / 반론 / 사실확인 / 전문 / 진행자)', '역할 할당', '근거 자료·참조 컨텍스트 (선택: 환각 검증 강화)', '예: 회의 코드: LIMA-72. 날짜: 2026년 5월 10일.',
      'NanoJSLLM 임베드'
    ],
    es: [
      'Midiendo hardware...', 'Probar ahora: js-nano Q4_0', '¿Cómo comprobar puertos abiertos en Windows?', '(Ctrl+Enter para enviar)', 'Script 1 línea (embed-kit.js / en línea)', 'Script 1 línea (embed-kit.js / flotante)', 'iframe simple',
      'Arrastra y suelta .gguf / .safetensors aquí', 'Cargar js-nano Q8_0', 'SLERP (Suave)', 'Linear', 'TIES (Resolver signos)', 'DARE (Recorte y reescala)', 'Ratio α', 'Suelta el 2.º .gguf / .safetensors aquí', 'Ajuste fino LoRA en navegador', 'Ejecutar LoRA', 'Logit Lens', 'Pega pares Q: / A: para entrenar y fusionar LoRA en el navegador',
      'NanoJSLLM Multicarga y Virtualización', 'Carga multimodelo, paginación LRU y comparación paralela', 'Perfil del dispositivo y memoria', 'Usado: 0 MB', 'Montaje virtual y multicarga', 'Añadir varios archivos', 'Montar js-nano Q4_0 + Q8_0', 'Liberar todo', 'Suelta varios archivos .gguf / .safetensors aquí',
      'ID Virtual', 'Estado', 'Tamaño est.', 'Backend', 'Paginaciones', 'Acciones',
      'Proveedor', 'OpenAI / API compatible', 'ID de nodo', 'ej. ext-1', 'Modelo', 'ej. gpt-4o-mini / llama3.2', 'URL del endpoint', 'URL por defecto si vacío', 'Solo en memoria del navegador', 'Nodos IA externos: 0',
      'Comparación, Flujo y Debate IA', 'Cuota', 'Comparar todos',
      'Distribución', 'Mesa redonda (Moderador centro)', 'Panel (Fila + Moderador)', 'Adversarial (Lados opuestos)', 'Pirámide (Experto -> Crítico -> Moderador)', 'Rondas', 'Sincronizar asientos', 'Mapa de asientos (Proponente / Crítico / Verificador / Experto / Moderador)', 'Asignación de roles', 'Contexto de referencia (opcional: verificación antialucinación)', 'ej. Código de reunión: LIMA-72.',
      'NanoJSLLM Incrustado'
    ],
    fr: [
      'Analyse du matériel...', 'Essayer : js-nano Q4_0', 'Comment vérifier les ports ouverts sous Windows ?', '(Ctrl+Entrée pour envoyer)', 'Script 1 ligne (embed-kit.js / intégré)', 'Script 1 ligne (embed-kit.js / flottant)', 'iframe simple',
      'Glissez-déposez .gguf / .safetensors ici', 'Charger js-nano Q8_0', 'SLERP (Doux)', 'Linéaire', 'TIES (Résolution des signes)', 'DARE (Élagage et mise à l’échelle)', 'Ratio α', 'Déposez le 2e .gguf / .safetensors ici', 'Fine-tuning LoRA dans le navigateur', 'Lancer LoRA', 'Logit Lens', 'Collez des paires Q: / A: pour entraîner et fusionner LoRA localement',
      'NanoJSLLM Multi-chargement & Virtualisation', 'Chargement multi-modèles, pagination LRU et comparaison parallèle', 'Profil matériel & budget mémoire', 'Utilisé : 0 Mo', 'Montage virtuel & multi-chargement', 'Ajouter plusieurs fichiers', 'Monter js-nano Q4_0 + Q8_0', 'Tout libérer', 'Déposez plusieurs fichiers .gguf / .safetensors ici',
      'ID virtuel', 'État', 'Taille est.', 'Backend', 'Chargements', 'Actions',
      'Fournisseur', 'OpenAI / API compatible', 'ID nœud', 'ex. ext-1', 'Modèle', 'ex. gpt-4o-mini / llama3.2', 'URL endpoint', 'URL par défaut si vide', 'En mémoire navigateur uniquement', 'Nœuds IA externes : 0',
      'Comparaison, Pipeline & Débat IA', 'Quota', 'Tout comparer',
      'Disposition', 'Table ronde (Modérateur au centre)', 'Panneau (Ligne + Modérateur)', 'Adversarial (Côtés opposés)', 'Pyramide (Expert -> Critique -> Modérateur)', 'Tours', 'Synchroniser les sièges', 'Plan des sièges (Proposant / Critique / Vérificateur / Expert / Modérateur)', 'Rôles', 'Contexte de référence (optionnel : vérification anti-hallucination)', 'ex. Code réunion : LIMA-72.',
      'NanoJSLLM Intégré'
    ],
    de: [
      'Hardware wird geprüft...', 'Jetzt testen: js-nano Q4_0', 'Wie prüft man offene Ports unter Windows?', '(Strg+Enter zum Senden)', '1-Zeilen-Skript (embed-kit.js / inline)', '1-Zeilen-Skript (embed-kit.js / schwebend)', 'Einfaches iframe',
      '.gguf / .safetensors hierher ziehen', 'js-nano Q8_0 laden', 'SLERP (Weich)', 'Linear', 'TIES (Vorzeichen lösen)', 'DARE (Ausdünnen & skalieren)', 'Anteil α', '2. .gguf / .safetensors hier ablegen', 'LoRA Fine-Tuning im Browser', 'LoRA starten', 'Logit Lens', 'Q: / A:-Paare einfügen und LoRA direkt im Browser trainieren & mergen',
      'NanoJSLLM Multi-Load & Virtualisierung', 'Mehrfach-Modellladen, LRU-Paging & Parallelvergleich', 'Geräteprofil & Speicherbudget', 'Belegt: 0 MB', 'Virtueller Mount & Multi-Load', 'Dateien hinzufügen', 'js-nano Q4_0 + Q8_0 mounten', 'Alle freigeben', 'Mehrere .gguf / .safetensors hier ablegen',
      'Virtuelle ID', 'Status', 'Größe', 'Backend', 'Page-Ins', 'Aktionen',
      'Anbieter', 'OpenAI / kompatible API', 'Knoten-ID', 'z. B. ext-1', 'Modellname', 'z. B. gpt-4o-mini / llama3.2', 'Endpunkt-URL', 'Standard-URL wenn leer', 'Nur im Browser-RAM gespeichert', 'Externe KI-Knoten: 0',
      'Broadcast, Pipeline & KI-Debatte', 'Kontingent', 'Alle vergleichen',
      'Sitzordnung', 'Runder Tisch (Moderator Mitte)', 'Panel (Reihe + Moderator)', 'Konfrontation (Gegenüber)', 'Pyramide (Experte -> Prüfer -> Moderator)', 'Runden', 'Sitze synchronisieren', 'Sitzplan (Vorschlag / Kritik / Fakten / Experte / Moderator)', 'Rollenzuweisung', 'Referenzkontext (optional: strenge Anti-Halluzinationsprüfung)', 'z. B. Meeting-Code: LIMA-72.',
      'NanoJSLLM Embed'
    ]
  };
  for (let i = 0; i < _UI_KEYS.length; i++) KEYS.push(_UI_KEYS[i]);
  for (const lc of Object.keys(D)) {
    const ext = _UI_D[lc] || _UI_D.en;
    for (let i = 0; i < ext.length; i++) D[lc].push(ext[i]);
  }

  const resolveLang = (pref) => {
    if (pref && pref !== 'auto' && D[pref]) return pref;
    const navs = (typeof navigator !== 'undefined' && (navigator.languages || (navigator.language ? [navigator.language] : []))) || [];
    for (const raw of navs) {
      const s = String(raw || '').trim();
      if (D[s]) return s;
      const low = s.toLowerCase();
      if (low.startsWith('zh-tw') || low.startsWith('zh-hk') || low.startsWith('zh-hant')) return 'zh-TW';
      if (low.startsWith('zh')) return 'zh-CN';
      const base = low.split('-')[0];
      if (D[base]) return base;
      if (base === 'no') return 'nb';
    }
    return 'en';
  };

  let pref = 'auto';
  try {
    const q = typeof location !== 'undefined' ? new URLSearchParams(location.search).get('lang') : null;
    if (q && (q === 'auto' || D[q])) pref = q;
    else if (typeof localStorage !== 'undefined') {
      const saved = localStorage.getItem('nanojsllm_lang');
      if (saved && (saved === 'auto' || D[saved])) pref = saved;
    }
  } catch (e) {}

  const EXTRA = {
    // index.html static keys
    hwMeasuring: { ja: '環境を計測中...', en: 'Measuring device hardware...' },
    btnTryPreset: { ja: 'まずは試す: js-nano Q4_0', en: 'Try: js-nano Q4_0' },
    btnVoice: { ja: '音声入力', en: 'Voice Input' },
    btnVoiceStop: { ja: '音声停止', en: 'Stop Voice' },
    btnMicRec: { ja: 'マイク録音(WAV)', en: 'Mic Record (WAV)' },
    btnMicStop: { ja: '録音終了', en: 'Stop Recording' },
    btnCam: { ja: 'カメラ', en: 'Camera' },
    lblAutoSend: { ja: '発話後に自動送信', en: 'Auto-send after speech' },
    lblTts: { ja: '音声読み上げ', en: 'Read aloud (TTS)' },
    btnCamSnap: { ja: '撮影して添付', en: 'Snap & Attach' },
    btnCamSend: { ja: '撮影して即送信', en: 'Snap & Send' },
    btnCamSwitch: { ja: 'カメラ切替', en: 'Switch Camera' },
    btnCamLive: { ja: 'リアルタイム読取', en: 'Live Vision' },
    btnCamLiveStop: { ja: 'リアルタイム停止', en: 'Stop Live Vision' },
    btnCamClose: { ja: '閉じる', en: 'Close' },
    defaultPrompt: { ja: 'Windowsで開いているポートを確認したい', en: 'Check which ports are open on Windows' },
    hintCtrlEnter: { ja: '(Ctrl+Enter で送信)', en: '(Ctrl+Enter to send)' },
    optScriptInline: { ja: '1行スクリプト (embed-kit.js / インライン)', en: '1-line script (embed-kit.js / inline)' },
    optScriptFloat: { ja: '1行スクリプト (embed-kit.js / 右下フローティング)', en: '1-line script (embed-kit.js / floating)' },
    optIframe: { ja: '素の iframe', en: 'Plain iframe' },
    // editor.html static keys
    dropMain: { ja: '.gguf / .safetensors をここにドロップ', en: 'Drop .gguf / .safetensors here' },
    btnSetQ8: { ja: 'Q8_0化', en: 'Convert to Q8_0' },
    optSlerp: { ja: 'SLERP (球面補間)', en: 'SLERP (Spherical)' },
    optLinear: { ja: 'Linear (線形補間)', en: 'Linear' },
    optTies: { ja: 'TIES (符号合意)', en: 'TIES' },
    optDare: { ja: 'DARE (ランダム間引き)', en: 'DARE' },
    lblAlpha: { ja: '比率 α (B の重み)', en: 'Ratio α (weight B)' },
    dropMerge: { ja: '合成する 2つ目のモデルをドロップ', en: 'Drop 2nd model to merge' },
    secLora: { ja: 'LoRA / Logit Lens 診断', en: 'LoRA & Logit Lens' },
    btnLoraRun: { ja: 'ステアリング適用', en: 'Apply Steering' },
    btnLens: { ja: 'Logit Lens 解析', en: 'Run Logit Lens' },
    hintLora: { ja: '選択層の活性化へステアリングベクトルを加算し推論変化を確認します', en: 'Add a steering vector to the selected layer and inspect logit shifts' },
    // multi.html static keys
    multiTitle: { ja: 'NanoJSLLM マルチモデル・外部連携', en: 'NanoJSLLM Multi-Model & External Mesh' },
    multiSub: { ja: '複数ローカルモデルの並列実行・外部 AI 連携・モデル合議', en: 'Parallel local models, external AI providers, and model council' },
    secProfile: { ja: 'ブラウザ容量プロファイル', en: 'Browser Memory Profile' },
    lblMemUsed: { ja: '使用メモリ', en: 'Memory Used' },
    secMount: { ja: 'ローカルモデル複数マウント', en: 'Mount Multiple Local Models' },
    btnPickMulti: { ja: 'モデルを追加', en: 'Add Model' },
    btnMountBoth: { ja: 'Q4 + Q8 を同時マウント', en: 'Mount Q4 + Q8' },
    btnClearAll: { ja: '全てアンロード', en: 'Unload All' },
    dropMulti: { ja: '複数の .gguf / .safetensors をドロップ', en: 'Drop multiple .gguf / .safetensors files' },
    thVId: { ja: '仮想ID', en: 'Virtual ID' },
    thState: { ja: '状態', en: 'State' },
    thSize: { ja: 'サイズ', en: 'Size' },
    thBackend: { ja: 'バックエンド', en: 'Backend' },
    thPageIn: { ja: 'ページイン', en: 'Page-ins' },
    thAction: { ja: '操作', en: 'Action' },
    lblProvider: { ja: 'プロバイダ', en: 'Provider' },
    optOpenAI: { ja: 'OpenAI 互換 API', en: 'OpenAI-compatible API' },
    lblNodeId: { ja: 'ノードID', en: 'Node ID' },
    phNodeId: { ja: '例: ext-gpt', en: 'e.g. ext-gpt' },
    lblModelName: { ja: 'モデル名', en: 'Model Name' },
    phModelName: { ja: '例: gpt-4o-mini', en: 'e.g. gpt-4o-mini' },
    lblEndpoint: { ja: 'エンドポイント URL', en: 'Endpoint URL' },
    phEndpoint: { ja: 'https://api.openai.com/v1/chat/completions', en: 'https://api.openai.com/v1/chat/completions' },
    phApiKey: { ja: 'API キー (ローカルメモリのみ保持)', en: 'API Key (held in memory only)' },
    lblExtNodes: { ja: '登録済み外部ノード', en: 'Registered External Nodes' },
    secCompare: { ja: '並列比較・リレー実行', en: 'Parallel Compare & Pipeline' },
    lblQuota: { ja: '同時実行上限', en: 'Concurrency Limit' },
    btnRunAll: { ja: '全モデル同時実行', en: 'Run All Models' },
    secCouncil: { ja: 'マルチモデル合議 (Council)', en: 'Multi-Model Council' },
    lblLayout: { ja: '合議形式', en: 'Layout' },
    optRoundtable: { ja: '円卓 (Roundtable)', en: 'Roundtable' },
    optPanel: { ja: 'パネル討論 (Panel)', en: 'Panel' },
    optAdversarial: { ja: '対抗討論 (Adversarial)', en: 'Adversarial' },
    optPyramid: { ja: 'ピラミッド統合 (Pyramid)', en: 'Pyramid' },
    lblRounds: { ja: 'ラウンド数', en: 'Rounds' },
    btnSyncSeats: { ja: '席を同期', en: 'Sync Seats' },
    btnCouncil: { ja: '合議を開始', en: 'Start Council' },
    lblSeatMap: { ja: '座席マップ', en: 'Seat Map' },
    lblRoleAssign: { ja: '役割割り当て', en: 'Role Assignment' },
    lblCouncilCtx: { ja: '合議コンテキスト', en: 'Council Context' },
    phCouncilCtx: { ja: '議論の前提条件や制約を入力...', en: 'Enter background context or constraints...' },
    embedTitle: { ja: 'NanoJSLLM 埋込ウィジェット', en: 'NanoJSLLM Embed Widget' },
    // Dynamic status & progress messages (index.html)
    lblUser: { ja: '自分', en: 'You' },
    lblAssistant: { ja: 'AI', en: 'AI' },
    sessMsgPersist: { ja: 'セッション保持 ON（スマホを閉じても復元）', en: 'Keep Session: ON (Restores after closing)' },
    sessMsgTab: { ja: 'セッション保持: タブ内のみ', en: 'Keep Session: Tab Only' },
    sessMsgOff: { ja: 'セッション保持: OFF（保存データを消去しました）', en: 'Keep Session: OFF (Saved data cleared)' },
    hwUnknown: { ja: '不明', en: 'Unknown' },
    hwNone: { ja: 'なし', en: 'None' },
    hwSkip: { ja: '環境計測スキップ', en: 'Hardware probe skipped' },
    hwSummary: { ja: '一括目安: {file}・ローカルは2GB超ストリーミング対応（RAM {ram}{vram} / GPU: {gpu} / ctx {ctx}）', en: 'Single-buffer cap: {file} · Local >2GB streaming supported (RAM {ram}{vram} / GPU: {gpu} / ctx {ctx})' },
    hwVram: { ja: ' / VRAM目安 {vram}', en: ' / VRAM est. {vram}' },
    msgParsing: { ja: '{name} を解析中 ({mb} MB)...', en: 'Parsing {name} ({mb} MB)...' },
    msgStreamParsing: { ja: '{name} をストリーミング解析中 ({mb} MB)...', en: 'Streaming-parsing {name} ({mb} MB)...' },
    msgParseFail: { ja: '解析失敗: {why}', en: 'Parse failed: {why}' },
    msgLoadFail: { ja: '読込失敗: {why}', en: 'Load failed: {why}' },
    msgLoadingLayers: { ja: '{name} をロード中 {pct}% ({layer}/{total} 層)...', en: 'Loading {name} {pct}% ({layer}/{total} layers)...' },
    msgReady: { ja: '準備完了 [{flags}] {name} (L={L}, D={D}, V={V})', en: 'Ready [{flags}] {name} (L={L}, D={D}, V={V})' },
    flagCached: { ja: 'キャッシュ済', en: 'cached' },
    flagRestored: { ja: 'セッション復元', en: 'restored' },
    flagStreaming: { ja: 'ストリーミング', en: 'streaming' },
    attImg: { ja: '[画像] {name}', en: '[Image] {name}' },
    attAud: { ja: '[音声] {name} ({sec}s)', en: '[Audio] {name} ({sec}s)' },
    attDoc: { ja: '[文書] {name} ({chars}文字)', en: '[Doc] {name} ({chars} chars)' },
    visionLoading: { ja: 'Vision mmproj を読込中: {name}...', en: 'Loading Vision mmproj: {name}...' },
    visionFail: { ja: 'Vision 読込失敗: {why}', en: 'Vision load failed: {why}' },
    visionReady: { ja: 'Vision 準備完了: {name} ({size}px, patch={patch}, outDim={outDim})', en: 'Vision ready: {name} ({size}px, patch={patch}, outDim={outDim})' },
    hintAttachReady: { ja: '読める添付: 文書(.txt/.md/.json/.csv等) | 画像: Vision 有効 | WAV: 長さ・Mel形状のみ', en: 'Readable: Docs (.txt/.md/.json/.csv) | Image: Vision enabled | WAV: metadata/mel only' },
    msgFetching: { ja: '取得中: {url}', en: 'Fetching: {url}' },
    msgCacheLoading: { ja: 'キャッシュから読込中...', en: 'Loading from cache...' },
    msgDownloading: { ja: 'ダウンロード中 {prog}', en: 'Downloading {prog}' },
    msgFetchFail: { ja: '取得失敗: {why}', en: 'Fetch failed: {why}' },
    msgGenerating: { ja: '生成中 ({backend})...', en: 'Generating ({backend})...' },
    msgPrefillProg: { ja: 'プロンプト処理中: 層 {layer}/{total} ({pct}% / {tokens} tok)...', en: 'Prefilling prompt: layer {layer}/{total} ({pct}% / {tokens} tok)...' },
    msgMetrics: { ja: '{chunks} tok / {ms} ms ({tps} tok/s, {backend})', en: '{chunks} tok / {ms} ms ({tps} tok/s, {backend})' },
    msgVoiceInterim: { ja: '認識中: {txt}', en: 'Listening: {txt}' },
    msgVoiceFinal: { ja: '確定: {txt}', en: 'Recognized: {txt}' },
    msgVoiceErr: { ja: '音声認識エラー: {err}', en: 'Voice error: {err}' },
    msgVoiceUnsup: { ja: 'このブラウザでは Web Speech API が利用できません（マイク録音 WAV をご利用ください）', en: 'Web Speech API is unavailable in this browser (use Mic Record WAV instead)' },
    msgVadSpeech: { ja: '発話検出 (RMS {rms})', en: 'Speech detected (RMS {rms})' },
    msgVadSilence: { ja: '無音 (RMS {rms})', en: 'Silence (RMS {rms})' },
    msgMicFail: { ja: 'マイク取得失敗: {why}', en: 'Mic error: {why}' },
    msgWavAttached: { ja: '録音WAVを添付しました ({sec}s, {rate}Hz)', en: 'Attached recorded WAV ({sec}s, {rate}Hz)' },
    msgNoRecData: { ja: '録音データなし', en: 'No recording data' },
    msgCamCaptureFail: { ja: 'カメラ映像を取得できません: {why}', en: 'Camera capture failed: {why}' },
    msgCamAttached: { ja: 'カメラ映像を添付しました ({w}x{h})', en: 'Attached camera frame ({w}x{h})' },
    msgCamStartFail: { ja: 'カメラ起動失敗: {why}', en: 'Camera start failed: {why}' },
    msgCamActive: { ja: 'カメラ起動中 ({mode})', en: 'Camera active ({mode})' },
    msgCamSwitch: { ja: 'カメラ切替: {mode}', en: 'Camera switched: {mode}' },
    msgCamLiveStop: { ja: 'リアルタイム読取を停止しました', en: 'Live Vision stopped' },
    msgCamLiveFrame: { ja: 'リアルタイム映像更新 ({w}x{h})', en: 'Live Vision frame ({w}x{h})' },
    msgCleared: { ja: '履歴を消去しました', en: 'History cleared' },
    msgRestoredSess: { ja: '前回セッション ({count}件) を復元しました', en: 'Restored previous session ({count} msgs)' },
    msgRestoringModel: { ja: '前回モデルをキャッシュから復元中: {url}', en: 'Restoring previous model from cache: {url}' },
    lblItems: { ja: '[{n}件]', en: '[{n} items]' },
    // Commercial-grade telemetry, ETA, theme, and engine settings
    btnThemeDark: { ja: 'ダーク', en: 'Dark' },
    btnThemeLight: { ja: 'ライト', en: 'Light' },
    telRuntime: { ja: '実行バックエンド', en: 'Runtime' },
    telMemory: { ja: 'メモリ (Heap / RAM)', en: 'Memory (Heap / RAM)' },
    telGpu: { ja: 'GPU / KV キャッシュ', en: 'GPU / KV Cache' },
    telSpeed: { ja: 'スループット', en: 'Throughput' },
    telEta: { ja: '進捗 / 推定残り時間', en: 'Progress / ETA' },
    telIdle: { ja: '待機中', en: 'Idle' },
    lblSysPrompt: { ja: 'システムプロンプト', en: 'System Prompt' },
    phSysPrompt: { ja: 'モデルの役割や出力形式の指示（任意）', en: 'Optional system instruction for role or output format' },
    lblLowMem: { ja: '低メモリ / 低VRAM モード', en: 'Low-Memory / Low-VRAM' },
    optAuto: { ja: '自動 (Auto)', en: 'Auto' },
    optLowMemOn: { ja: 'ON (Ping-Pong + Q8 KV)', en: 'ON (Ping-Pong + Q8 KV)' },
    optLowMemOff: { ja: 'OFF (最高速・全常駐優先)', en: 'OFF (Max Speed)' },
    lblVramBudget: { ja: 'VRAM 予算 (MB / 0=自動)', en: 'VRAM Budget (MB, 0=Auto)' },
    lblKvQuant: { ja: 'KV キャッシュ量子化', en: 'KV Cache Quant' },
    optKvQ8: { ja: 'Q8 (INT8 / VRAM半減)', en: 'Q8 (INT8 -50% VRAM)' },
    optKvF16: { ja: 'F16 (標準)', en: 'F16 (Standard)' },
    lblStopSeq: { ja: '停止文字列 (カンマ区切り)', en: 'Stop Sequences (comma-sep)' },
    lblTrace: { ja: '処理詳細・ボトルネック計測 (Profiler)', en: 'Execution Trace & Bottleneck Profiler' },
    btnApplyEngine: { ja: 'エンジン設定を適用', en: 'Apply Engine Settings' },
    msgEngineApplied: { ja: 'エンジン設定を更新しました（次回モデル読込または新規会話から反映）', en: 'Engine settings updated (applies on next load or new session)' },
    msgGenEta: { ja: '生成中 {cur}/{max} tok · {tps} tok/s · 残り約 {eta}s ({backend})', en: 'Generating {cur}/{max} tok · {tps} tok/s · ETA {eta}s ({backend})' },
    msgLoadEta: { ja: '{name} ロード中 {pct}% ({layer}/{total}層) · 残り約 {eta}s', en: 'Loading {name} {pct}% ({layer}/{total}L) · ETA {eta}s' },
    msgDoneMetrics: { ja: '{chunks} tok · {ms} ms · {tps} tok/s · TTFT {ttft}s ({backend})', en: '{chunks} tok · {ms} ms · {tps} tok/s · TTFT {ttft}s ({backend})' },
    btnEnsemble: { ja: 'ロジット平均化アンサンブル実行', en: 'Run Logit-Averaged Ensemble' },
    secEnsemble: { ja: '適応型レプリカプール & ロジット平均化', en: 'Adaptive Replica Pool & Logit Averaging' }
  };

  let active = resolveLang(pref);
  const t = (key, vars) => {
    let str = null;
    const idx = KEYS.indexOf(key);
    if (idx >= 0) str = (D[active] && D[active][idx]) || D.en[idx] || key;
    else if (EXTRA[key]) str = EXTRA[key][active] || EXTRA[key].en || key;
    else str = key;
    if (vars && typeof vars === 'object') {
      str = str.replace(/\{(\w+)\}/g, (_, k) => (vars[k] !== undefined && vars[k] !== null) ? String(vars[k]) : '');
    }
    return str;
  };
  const apply = (root) => {
    if (typeof document === 'undefined') return;
    document.documentElement.lang = active;
    document.documentElement.dir = RTL[active] ? 'rtl' : 'ltr';
    const scope = root || document;
    for (const el of scope.querySelectorAll('[data-i18n]')) {
      if (el.dataset && el.dataset.i18nLock === '1') continue;
      el.textContent = t(el.getAttribute('data-i18n'));
    }
    for (const el of scope.querySelectorAll('[data-i18n-ph]')) el.setAttribute('placeholder', t(el.getAttribute('data-i18n-ph')));
    for (const el of scope.querySelectorAll('[data-i18n-val]')) {
      const k = el.getAttribute('data-i18n-val');
      if (!el.dataset.i18nBound) {
        el.dataset.i18nBound = '1';
        el.addEventListener('input', () => { el.dataset.i18nDirty = '1'; });
      }
      if (!el.dataset.i18nDirty) el.value = t(k);
    }
  };
  const set = (code) => {
    pref = (code && (code === 'auto' || D[code])) ? code : 'auto';
    active = resolveLang(pref);
    try { if (typeof localStorage !== 'undefined') localStorage.setItem('nanojsllm_lang', pref); } catch (e) {}
    apply();
    if (G.NanoLayout && typeof G.NanoLayout.refreshLabels === 'function') G.NanoLayout.refreshLabels();
    return active;
  };
  const mountSelect = (sel) => {
    if (!sel) return;
    sel.textContent = '';
    for (const [code, label] of LANGS) {
      const opt = document.createElement('option');
      opt.value = code;
      opt.textContent = code === 'auto' ? ('Auto (' + active + ')') : label;
      if (code === pref) opt.selected = true;
      sel.appendChild(opt);
    }
    sel.addEventListener('change', () => {
      set(sel.value);
      sel.options[0].textContent = 'Auto (' + active + ')';
    });
    apply();
    if (G.NanoLayout && typeof G.NanoLayout.mount === 'function') G.NanoLayout.mount(sel);
  };

  /* ---- Responsive Device (Phone/Tablet/Desktop) & Orientation (Auto / Portrait / Landscape / OFF) ---- */
  const LAYOUT_LABELS = {
    "ja": {
      "phone": "スマホ",
      "tablet": "タブレット",
      "desktop": "PC",
      "portrait": "縦",
      "landscape": "横",
      "auto": "縦横: 自動",
      "lockP": "縦 (ON)",
      "lockL": "横 (ON)",
      "off": "自動切替 OFF",
      "tip": "クリックで縦/横を切替"
    },
    "en": {
      "phone": "Phone",
      "tablet": "Tablet",
      "desktop": "PC",
      "portrait": "Portrait",
      "landscape": "Landscape",
      "auto": "Orient: Auto",
      "lockP": "Portrait (ON)",
      "lockL": "Landscape (ON)",
      "off": "Auto-Switch OFF",
      "tip": "Click to flip Portrait / Landscape"
    },
    "zh-CN": {
      "phone": "手机",
      "tablet": "平板",
      "desktop": "PC",
      "portrait": "竖屏",
      "landscape": "横屏",
      "auto": "方向: 自动",
      "lockP": "竖屏 (开)",
      "lockL": "横屏 (开)",
      "off": "自动切换 关",
      "tip": "点击切换竖屏/横屏"
    },
    "zh-TW": {
      "phone": "手機",
      "tablet": "平板",
      "desktop": "PC",
      "portrait": "直向",
      "landscape": "橫向",
      "auto": "方向: 自動",
      "lockP": "直向 (開)",
      "lockL": "橫向 (開)",
      "off": "自動切換 關",
      "tip": "點擊切換直向/橫向"
    },
    "ko": {
      "phone": "폰",
      "tablet": "태블릿",
      "desktop": "PC",
      "portrait": "세로",
      "landscape": "가로",
      "auto": "방향: 자동",
      "lockP": "세로 (ON)",
      "lockL": "가로 (ON)",
      "off": "자동전환 OFF",
      "tip": "클릭하여 세로/가로 전환"
    },
    "es": {
      "phone": "Móvil",
      "tablet": "Tablet",
      "desktop": "PC",
      "portrait": "Vert",
      "landscape": "Horiz",
      "auto": "Orient: Auto",
      "lockP": "Vertical (ON)",
      "lockL": "Horizontal (ON)",
      "off": "Auto-giro OFF",
      "tip": "Clic para cambiar vertical/horizontal"
    },
    "fr": {
      "phone": "Mobile",
      "tablet": "Tablette",
      "desktop": "PC",
      "portrait": "Port",
      "landscape": "Pays",
      "auto": "Orient: Auto",
      "lockP": "Portrait (ON)",
      "lockL": "Paysage (ON)",
      "off": "Rotation OFF",
      "tip": "Cliquer pour basculer portrait/paysage"
    },
    "de": {
      "phone": "Handy",
      "tablet": "Tablet",
      "desktop": "PC",
      "portrait": "Hoch",
      "landscape": "Quer",
      "auto": "Ausricht: Auto",
      "lockP": "Hoch (EIN)",
      "lockL": "Quer (EIN)",
      "off": "Auto-Dreh AUS",
      "tip": "Klicken zum Wechseln Hoch/Quer"
    },
    "it": {
      "phone": "Cell",
      "tablet": "Tablet",
      "desktop": "PC",
      "portrait": "Vert",
      "landscape": "Oriz",
      "auto": "Orient: Auto",
      "lockP": "Verticale (ON)",
      "lockL": "Orizzontale (ON)",
      "off": "Auto-rot OFF",
      "tip": "Clicca per invertire verticale/orizzontale"
    },
    "pt": {
      "phone": "Cel",
      "tablet": "Tablet",
      "desktop": "PC",
      "portrait": "Retr",
      "landscape": "Pais",
      "auto": "Orient: Auto",
      "lockP": "Retrato (ON)",
      "lockL": "Paisagem (ON)",
      "off": "Auto-giro OFF",
      "tip": "Clique para alternar retrato/paisagem"
    },
    "ru": {
      "phone": "Смарт",
      "tablet": "Планшет",
      "desktop": "ПК",
      "portrait": "Верт",
      "landscape": "Гориз",
      "auto": "Ориент: Авто",
      "lockP": "Верт (ВКЛ)",
      "lockL": "Гориз (ВКЛ)",
      "off": "Автоповорот ВЫКЛ",
      "tip": "Нажмите для смены ориентации"
    },
    "ar": {
      "phone": "هاتف",
      "tablet": "لوحي",
      "desktop": "حاسوب",
      "portrait": "عمودي",
      "landscape": "أفقي",
      "auto": "الاتجاه: تلقائي",
      "lockP": "عمودي (تشغيل)",
      "lockL": "أفقي (تشغيل)",
      "off": "تبديل تلقائي إيقاف",
      "tip": "انقر لتبديل عمودي/أفقي"
    },
    "hi": {
      "phone": "फ़ोन",
      "tablet": "टैबलेट",
      "desktop": "PC",
      "portrait": "खड़ा",
      "landscape": "आड़ा",
      "auto": "दिशा: ऑटो",
      "lockP": "खड़ा (ON)",
      "lockL": "आड़ा (ON)",
      "off": "ऑटो-स्विच OFF",
      "tip": "खड़ा/आड़ा बदलने के लिए क्लिक करें"
    },
    "id": {
      "phone": "HP",
      "tablet": "Tablet",
      "desktop": "PC",
      "portrait": "Potret",
      "landscape": "Lanskap",
      "auto": "Orient: Auto",
      "lockP": "Potret (ON)",
      "lockL": "Lanskap (ON)",
      "off": "Auto-Putar OFF",
      "tip": "Klik untuk balik potret/lanskap"
    },
    "vi": {
      "phone": "ĐThoại",
      "tablet": "MTB",
      "desktop": "PC",
      "portrait": "Dọc",
      "landscape": "Ngang",
      "auto": "Hướng: Tự động",
      "lockP": "Dọc (BẬT)",
      "lockL": "Ngang (BẬT)",
      "off": "Tự xoay TẮT",
      "tip": "Nhấn để đổi dọc/ngang"
    },
    "th": {
      "phone": "มือถือ",
      "tablet": "แท็บเล็ต",
      "desktop": "PC",
      "portrait": "แนวตั้ง",
      "landscape": "แนวนอน",
      "auto": "แนว: อัตโนมัติ",
      "lockP": "แนวตั้ง (เปิด)",
      "lockL": "แนวนอน (เปิด)",
      "off": "หมุนอัตโนมัติ ปิด",
      "tip": "คลิกเพื่อสลับแนวตั้ง/แนวนอน"
    },
    "tr": {
      "phone": "Tel",
      "tablet": "Tablet",
      "desktop": "PC",
      "portrait": "Dikey",
      "landscape": "Yatay",
      "auto": "Yön: Oto",
      "lockP": "Dikey (AÇIK)",
      "lockL": "Yatay (AÇIK)",
      "off": "Oto-Döndür KAPALI",
      "tip": "Dikey/Yatay değiştirmek için tıkla"
    },
    "nl": {
      "phone": "Mobiel",
      "tablet": "Tablet",
      "desktop": "PC",
      "portrait": "Staan",
      "landscape": "Lig",
      "auto": "Oriënt: Auto",
      "lockP": "Staand (AAN)",
      "lockL": "Liggend (AAN)",
      "off": "Auto-draai UIT",
      "tip": "Klik om staand/liggend te wisselen"
    },
    "pl": {
      "phone": "Tel",
      "tablet": "Tablet",
      "desktop": "PC",
      "portrait": "Pion",
      "landscape": "Poz",
      "auto": "Orient: Auto",
      "lockP": "Pion (WŁ)",
      "lockL": "Poziom (WŁ)",
      "off": "Auto-obrót WYŁ",
      "tip": "Kliknij, aby przełączyć pion/poziom"
    },
    "uk": {
      "phone": "Смарт",
      "tablet": "Планшет",
      "desktop": "ПК",
      "portrait": "Верт",
      "landscape": "Гориз",
      "auto": "Орієнт: Авто",
      "lockP": "Верт (УВІМК)",
      "lockL": "Гориз (УВІМК)",
      "off": "Автоповорот ВИМК",
      "tip": "Натисніть для зміни орієнтації"
    },
    "sv": {
      "phone": "Mobil",
      "tablet": "Platta",
      "desktop": "PC",
      "portrait": "Stå",
      "landscape": "Ligg",
      "auto": "Riktn: Auto",
      "lockP": "Stående (PÅ)",
      "lockL": "Liggande (PÅ)",
      "off": "Auto-rotera AV",
      "tip": "Klicka för att växla stående/liggande"
    },
    "da": {
      "phone": "Mobil",
      "tablet": "Tablet",
      "desktop": "PC",
      "portrait": "Stå",
      "landscape": "Lig",
      "auto": "Retn: Auto",
      "lockP": "Stående (TIL)",
      "lockL": "Liggende (TIL)",
      "off": "Auto-roter FRA",
      "tip": "Klik for at skifte stående/liggende"
    },
    "fi": {
      "phone": "Puhelin",
      "tablet": "Tabletti",
      "desktop": "PC",
      "portrait": "Pysty",
      "landscape": "Vaaka",
      "auto": "Suunta: Auto",
      "lockP": "Pysty (PÄÄLLÄ)",
      "lockL": "Vaaka (PÄÄLLÄ)",
      "off": "Auto-kääntö POIS",
      "tip": "Vaihda pysty/vaaka napsauttamalla"
    },
    "nb": {
      "phone": "Mobil",
      "tablet": "Brett",
      "desktop": "PC",
      "portrait": "Stå",
      "landscape": "Ligg",
      "auto": "Retn: Auto",
      "lockP": "Stående (PÅ)",
      "lockL": "Liggende (PÅ)",
      "off": "Auto-roter AV",
      "tip": "Klikk for å bytte stående/liggende"
    },
    "cs": {
      "phone": "Mobil",
      "tablet": "Tablet",
      "desktop": "PC",
      "portrait": "Svisle",
      "landscape": "Vodor",
      "auto": "Orient: Auto",
      "lockP": "Svisle (ZAP)",
      "lockL": "Vodorovně (ZAP)",
      "off": "Auto-otáčení VYP",
      "tip": "Kliknutím přepnete svisle/vodorovně"
    },
    "el": {
      "phone": "Κινητό",
      "tablet": "Tablet",
      "desktop": "PC",
      "portrait": "Κάθετο",
      "landscape": "Οριζ",
      "auto": "Προσ: Αυτόματο",
      "lockP": "Κάθετο (ΝΑΙ)",
      "lockL": "Οριζόντιο (ΝΑΙ)",
      "off": "Αυτ. περιστρ. ΟΧΙ",
      "tip": "Κλικ για εναλλαγή κάθετου/οριζόντιου"
    },
    "he": {
      "phone": "נייד",
      "tablet": "טאבלט",
      "desktop": "מחשב",
      "portrait": "אנכי",
      "landscape": "אופקי",
      "auto": "כיוון: אוטו",
      "lockP": "אנכי (פעיל)",
      "lockL": "אופקי (פעיל)",
      "off": "סיבוב אוטו כבוי",
      "tip": "לחץ להחלפת אנכי/אופקי"
    },
    "fa": {
      "phone": "موبایل",
      "tablet": "تبلت",
      "desktop": "PC",
      "portrait": "عمودی",
      "landscape": "افقی",
      "auto": "جهت: خودکار",
      "lockP": "عمودی (روشن)",
      "lockL": "افقی (روشن)",
      "off": "چرخش خودکار خاموش",
      "tip": "برای تغییر عمودی/افقی کلیک کنید"
    },
    "ro": {
      "phone": "Telefon",
      "tablet": "Tabletă",
      "desktop": "PC",
      "portrait": "Port",
      "landscape": "Peis",
      "auto": "Orient: Auto",
      "lockP": "Portret (ON)",
      "lockL": "Peisaj (ON)",
      "off": "Auto-rotire OFF",
      "tip": "Clic pentru a comuta portret/peisaj"
    },
    "hu": {
      "phone": "Mobil",
      "tablet": "Tablet",
      "desktop": "PC",
      "portrait": "Álló",
      "landscape": "Fekvő",
      "auto": "Irán: Auto",
      "lockP": "Álló (BE)",
      "lockL": "Fekvő (BE)",
      "off": "Auto-forgatás KI",
      "tip": "Kattints álló/fekvő váltáshoz"
    }
  };
  const layoutLbl = () => LAYOUT_LABELS[active] || LAYOUT_LABELS.en;

  const detectDevice = (win) => {
    const w = win || (typeof window !== 'undefined' ? window : null);
    if (!w) return { formFactor: 'desktop', orientation: 'landscape', width: 0, height: 0, touch: false };
    const width = Math.max(0, Number(w.innerWidth || (w.screen && w.screen.width) || 0));
    const height = Math.max(0, Number(w.innerHeight || (w.screen && w.screen.height) || 0));
    const nav = w.navigator || (typeof navigator !== 'undefined' ? navigator : null);
    const ua = String((nav && nav.userAgent) || '');
    const maxTouch = Number((nav && nav.maxTouchPoints) || 0);
    const coarse = typeof w.matchMedia === 'function' ? !!w.matchMedia('(pointer: coarse)').matches : false;
    const touch = maxTouch > 0 || coarse || ('ontouchstart' in w);
    const shortSide = Math.min(width, height);
    const longSide = Math.max(width, height);
    const isIPadOS = /Macintosh/i.test(ua) && maxTouch > 1;
    const isPhoneUA = /iPhone|iPod|Android.*Mobile|Windows Phone/i.test(ua);
    const isTabletUA = isIPadOS || /iPad|Tablet|PlayBook|Silk/i.test(ua) || (/Android/i.test(ua) && !/Mobile/i.test(ua));
    const isDesktopOS = /Windows NT|Macintosh|Linux x86_64|CrOS/i.test(ua) && !isIPadOS && !isPhoneUA && !isTabletUA;
    let formFactor = 'desktop';
    if (width > 0 && height > 0) {
      if (width < 640 || (touch && !isDesktopOS && shortSide < 540) || (isPhoneUA && shortSide < 640)) {
        formFactor = 'phone';
      } else if (isTabletUA || (!isDesktopOS && width <= 1024 && height <= 1366 && touch) || (width <= 960 && width >= 640)) {
        formFactor = 'tablet';
      }
    } else if (isPhoneUA) formFactor = 'phone';
    else if (isTabletUA) formFactor = 'tablet';
    let orientation = width >= height ? 'landscape' : 'portrait';
    try {
      if (w.screen && w.screen.orientation && typeof w.screen.orientation.type === 'string') {
        if (w.screen.orientation.type.startsWith('portrait')) orientation = 'portrait';
        else if (w.screen.orientation.type.startsWith('landscape')) orientation = 'landscape';
      }
    } catch (e) {}
    return { formFactor: formFactor, orientation: orientation, width: width, height: height, touch: touch };
  };

  let orientMode = 'auto'; // 'auto' | 'portrait' | 'landscape' | 'off'
  let lockedOrient = null; // snapshot when orientMode === 'off'
  try {
    const qo = typeof location !== 'undefined' ? new URLSearchParams(location.search).get('orient') : null;
    if (qo && (qo === 'auto' || qo === 'portrait' || qo === 'landscape' || qo === 'off')) orientMode = qo;
    else if (typeof localStorage !== 'undefined') {
      const sv = localStorage.getItem('nanojsllm_orient_mode');
      if (sv === 'auto' || sv === 'portrait' || sv === 'landscape' || sv === 'off') orientMode = sv;
      const sl = localStorage.getItem('nanojsllm_orient_locked');
      if (sl === 'portrait' || sl === 'landscape') lockedOrient = sl;
    }
  } catch (e) {}

  let _layoutMounted = false;
  let _orientSel = null;
  let _orientBadge = null;
  let _lastState = { formFactor: 'desktop', orientation: 'landscape', mode: orientMode, autoSwitch: orientMode === 'auto', width: 0, height: 0 };

  const injectResponsiveCSS = () => {
    if (typeof document === 'undefined' || document.getElementById('nj-responsive-style')) return;
    const st = document.createElement('style');
    st.id = 'nj-responsive-style';
    st.textContent = [
      '.nj-layout-ctl{display:inline-flex;align-items:center;gap:4px;flex-wrap:nowrap;}',
      '.nj-dev-pill{font-family:ui-monospace,Consolas,monospace;font-size:0.74rem;padding:3px 7px;border:1px solid var(--line);background:var(--field);color:var(--ink);cursor:pointer;white-space:nowrap;line-height:1.2;}',
      '.nj-dev-pill:hover{border-color:var(--ink);}',
      '.nj-orient-sel{padding:3px 6px;border:1px solid var(--line);background:var(--field);color:var(--ink);font-size:0.76rem;max-width:132px;}',
      /* Phone layout */
      'html[data-device="phone"] body{max-width:100%!important;padding:10px 10px 28px!important;}',
      'html[data-device="phone"] header{gap:6px;padding-bottom:8px;margin-bottom:12px;}',
      'html[data-device="phone"] nav{flex-wrap:wrap;gap:6px;width:100%;}',
      'html[data-device="phone"] fieldset{padding:10px 10px 12px;margin-bottom:12px;}',
      'html[data-device="phone"] button,html[data-device="phone"] select{min-height:36px;}',
      'html[data-device="phone"] input[type="text"],html[data-device="phone"] input[type="number"],html[data-device="phone"] textarea{font-size:16px;}',
      'html[data-device="phone"] .params{grid-template-columns:repeat(2,1fr)!important;}',
      'html[data-device="phone"] .cols{grid-template-columns:1fr!important;}',
      'html[data-device="phone"] .ext-grid{grid-template-columns:1fr!important;}',
      'html[data-device="phone"] table{display:block;overflow-x:auto;-webkit-overflow-scrolling:touch;}',
      'html[data-device="phone"][data-orientation="portrait"] #chatLog{max-height:340px;}',
      'html[data-device="phone"][data-orientation="landscape"] body{padding:8px 14px 20px!important;}',
      'html[data-device="phone"][data-orientation="landscape"] #chatLog{max-height:180px;}',
      'html[data-device="phone"][data-orientation="landscape"] .params{grid-template-columns:repeat(3,1fr)!important;}',
      /* Tablet layout */
      'html[data-device="tablet"] body{max-width:100%!important;padding:14px 18px 32px!important;}',
      'html[data-device="tablet"] button,html[data-device="tablet"] select{min-height:34px;}',
      'html[data-device="tablet"][data-orientation="portrait"] .cols{grid-template-columns:1fr!important;}',
      'html[data-device="tablet"][data-orientation="landscape"] .cols{grid-template-columns:1.15fr 1fr!important;}',
      /* Explicit orientation layout overrides (works on Phone / Tablet / PC) */
      'html[data-orient-mode="portrait"][data-device="desktop"] body{max-width:540px!important;display:block!important;}',
      'html[data-orient-mode="portrait"] .cols{grid-template-columns:1fr!important;}',
      'html[data-orient-mode="portrait"] .grid{grid-template-columns:1fr!important;}',
      'html[data-has-chat="1"][data-orientation="landscape"][data-device="tablet"] body,html[data-has-chat="1"][data-orient-mode="landscape"] body{max-width:1280px!important;display:grid;grid-template-columns:minmax(300px,0.92fr) minmax(360px,1.25fr);gap:14px;align-items:start;}',
      'html[data-has-chat="1"][data-orientation="landscape"][data-device="tablet"] header,html[data-has-chat="1"][data-orientation="landscape"][data-device="tablet"] footer,html[data-has-chat="1"][data-orient-mode="landscape"] header,html[data-has-chat="1"][data-orient-mode="landscape"] footer{grid-column:1 / -1;}',
      'html[data-has-chat="1"][data-orientation="landscape"][data-device="tablet"] fieldset,html[data-has-chat="1"][data-orient-mode="landscape"] fieldset{margin-bottom:0;}',
      'html[data-has-chat="1"][data-orientation="landscape"][data-device="tablet"] #chatLog,html[data-has-chat="1"][data-orient-mode="landscape"] #chatLog{max-height:380px;min-height:180px;}',
      /* Embed compact adjustments */
      'html[data-is-embed="1"] .nj-dev-pill{font-size:10px;padding:2px 5px;min-height:auto!important;}',
      'html[data-is-embed="1"] .nj-orient-sel{font-size:11px;padding:2px 4px;min-height:auto!important;}',
      'html[data-is-embed="1"][data-orientation="portrait"] pre{max-height:260px;}',
      'html[data-is-embed="1"][data-orientation="landscape"] pre{max-height:160px;}'
    ].join('\n');
    (document.head || document.documentElement).appendChild(st);
  };

  const tryScreenOrientation = (mode) => {
    try {
      const so = typeof screen !== 'undefined' && screen.orientation;
      if (!so) return;
      if (mode === 'auto' && typeof so.unlock === 'function') so.unlock();
      else if ((mode === 'portrait' || mode === 'landscape') && typeof so.lock === 'function') {
        const p = so.lock(mode);
        if (p && typeof p.catch === 'function') p.catch(() => {});
      }
    } catch (e) {}
  };

  const refreshLayoutLabels = () => {
    const L = layoutLbl();
    if (_orientSel) {
      const vals = [['auto', L.auto], ['portrait', L.lockP], ['landscape', L.lockL], ['off', L.off]];
      for (let i = 0; i < vals.length; i++) {
        if (_orientSel.options[i]) _orientSel.options[i].textContent = vals[i][1];
      }
      _orientSel.value = orientMode;
    }
    if (_orientBadge) {
      const devTxt = L[_lastState.formFactor] || _lastState.formFactor;
      const oriTxt = L[_lastState.orientation] || _lastState.orientation;
      const lockMark = orientMode === 'auto' ? '' : (orientMode === 'off' ? ' [OFF]' : ' [ON]');
      _orientBadge.textContent = devTxt + '·' + oriTxt + lockMark;
      _orientBadge.title = L.tip + ' (' + _lastState.width + 'x' + _lastState.height + ')';
    }
  };

  const applyLayout = (fromResize) => {
    if (typeof document === 'undefined') return _lastState;
    const det = detectDevice();
    let effOrient = det.orientation;
    if (orientMode === 'portrait') effOrient = 'portrait';
    else if (orientMode === 'landscape') effOrient = 'landscape';
    else if (orientMode === 'off') {
      if (!lockedOrient) lockedOrient = det.orientation;
      effOrient = lockedOrient;
    } else {
      lockedOrient = null;
    }
    const root = document.documentElement;
    root.dataset.device = det.formFactor;
    root.dataset.orientation = effOrient;
    root.dataset.orientMode = orientMode;
    root.dataset.orientAuto = orientMode === 'auto' ? 'on' : 'off';
    if (document.getElementById('chatLog')) root.dataset.hasChat = '1';
    if (document.querySelector('.box .top')) root.dataset.isEmbed = '1';
    _lastState = {
      formFactor: det.formFactor,
      orientation: effOrient,
      detectedOrientation: det.orientation,
      mode: orientMode,
      autoSwitch: orientMode === 'auto',
      width: det.width,
      height: det.height,
      touch: det.touch
    };
    refreshLayoutLabels();
    if (!fromResize && typeof CustomEvent === 'function') {
      try { window.dispatchEvent(new CustomEvent('nanojsllm:layout', { detail: _lastState })); } catch (e) {}
    }
    return _lastState;
  };

  const setOrientMode = (mode) => {
    if (mode !== 'auto' && mode !== 'portrait' && mode !== 'landscape' && mode !== 'off') mode = 'auto';
    if (mode === 'off') {
      lockedOrient = _lastState.orientation || detectDevice().orientation;
    } else if (mode === 'auto') {
      lockedOrient = null;
    }
    orientMode = mode;
    try {
      if (typeof localStorage !== 'undefined') {
        localStorage.setItem('nanojsllm_orient_mode', orientMode);
        if (lockedOrient) localStorage.setItem('nanojsllm_orient_locked', lockedOrient);
        else localStorage.removeItem('nanojsllm_orient_locked');
      }
    } catch (e) {}
    tryScreenOrientation(orientMode);
    return applyLayout(false);
  };

  const toggleAutoOrient = () => setOrientMode(orientMode === 'auto' ? 'off' : 'auto');

  const flipOrientation = () => {
    const cur = _lastState.orientation || detectDevice().orientation;
    return setOrientMode(cur === 'portrait' ? 'landscape' : 'portrait');
  };

  /* バッジクリック時は auto -> portrait -> landscape -> auto と循環し、必ず PC 標準表示へ戻せるようにする */
  const cycleOrientMode = () => {
    if (orientMode === 'auto') return setOrientMode('portrait');
    if (orientMode === 'portrait') return setOrientMode('landscape');
    return setOrientMode('auto');
  };

  const mountLayout = (anchorEl) => {
    if (typeof document === 'undefined') return;
    injectResponsiveCSS();
    if (!_layoutMounted) {
      _layoutMounted = true;
      let rafId = 0;
      const onResize = () => {
        if (rafId) return;
        const schedule = typeof requestAnimationFrame === 'function' ? requestAnimationFrame : (fn) => setTimeout(fn, 16);
        rafId = schedule(() => { rafId = 0; applyLayout(true); });
      };
      if (typeof window !== 'undefined') {
        window.addEventListener('resize', onResize, { passive: true });
        window.addEventListener('orientationchange', onResize, { passive: true });
      }
      try {
        if (typeof screen !== 'undefined' && screen.orientation && typeof screen.orientation.addEventListener === 'function') {
          screen.orientation.addEventListener('change', onResize);
        }
      } catch (e) {}
    }
    if (anchorEl && anchorEl.parentNode && !document.getElementById('orientSel')) {
      const wrap = document.createElement('span');
      wrap.className = 'nj-layout-ctl';
      const badge = document.createElement('button');
      badge.type = 'button';
      badge.id = 'deviceBadge';
      badge.className = 'nj-dev-pill';
      badge.addEventListener('click', () => cycleOrientMode());
      const sel = document.createElement('select');
      sel.id = 'orientSel';
      sel.className = 'nj-orient-sel';
      sel.setAttribute('aria-label', 'Orientation');
      const L = layoutLbl();
      for (const [val, label] of [['auto', L.auto], ['portrait', L.lockP], ['landscape', L.lockL], ['off', L.off]]) {
        const opt = document.createElement('option');
        opt.value = val;
        opt.textContent = label;
        if (val === orientMode) opt.selected = true;
        sel.appendChild(opt);
      }
      sel.addEventListener('change', () => setOrientMode(sel.value));
      wrap.appendChild(badge);
      wrap.appendChild(sel);
      anchorEl.parentNode.insertBefore(wrap, anchorEl);
      _orientBadge = badge;
      _orientSel = sel;
    }
    applyLayout(false);
  };

  G.NanoLayout = {
    detectDevice: detectDevice,
    getState: () => Object.assign({}, _lastState),
    getMode: () => orientMode,
    setMode: setOrientMode,
    toggleAuto: toggleAutoOrient,
    flip: flipOrientation,
    apply: applyLayout,
    refreshLabels: refreshLayoutLabels,
    mount: mountLayout
  };

  /* ---- Selectable Session Persistence (Mobile Sleep / Tab Eviction / Reload Recovery) ---- */
  const SESS_MODE_KEY = 'nanojsllm_session_mode';
  const SESS_PREFIX = 'nanojsllm_sess_';
  let sessMode = 'persist'; // 'persist' (localStorage) | 'tab' (sessionStorage) | 'off' (RAM only)
  try {
    const qs = typeof location !== 'undefined' ? new URLSearchParams(location.search).get('session') : null;
    if (qs === 'persist' || qs === 'tab' || qs === 'off') sessMode = qs;
    else if (typeof localStorage !== 'undefined') {
      const sv = localStorage.getItem(SESS_MODE_KEY);
      if (sv === 'persist' || sv === 'tab' || sv === 'off') sessMode = sv;
    }
  } catch (e) {}

  let _wakeLock = null;
  const _getStore = (mode) => {
    try {
      if (mode === 'persist' && typeof localStorage !== 'undefined') return localStorage;
      if (mode === 'tab' && typeof sessionStorage !== 'undefined') return sessionStorage;
    } catch (e) {}
    return null;
  };
  const _clearKeyEverywhere = (key) => {
    const k = SESS_PREFIX + String(key || 'default');
    try { if (typeof localStorage !== 'undefined') localStorage.removeItem(k); } catch (e) {}
    try { if (typeof sessionStorage !== 'undefined') sessionStorage.removeItem(k); } catch (e) {}
  };
  const sessSave = (key, data) => {
    if (sessMode === 'off') return false;
    const st = _getStore(sessMode);
    if (!st) return false;
    try {
      st.setItem(SESS_PREFIX + String(key || 'default'), JSON.stringify({ v: 1, ts: Date.now(), data: data }));
      return true;
    } catch (e) { return false; }
  };
  const sessLoad = (key) => {
    if (sessMode === 'off') return null;
    const k = SESS_PREFIX + String(key || 'default');
    const st = _getStore(sessMode);
    if (!st) return null;
    try {
      const raw = st.getItem(k);
      if (!raw) return null;
      const parsed = JSON.parse(raw);
      return (parsed && parsed.v === 1) ? parsed.data : null;
    } catch (e) { return null; }
  };
  const sessClear = (key) => { _clearKeyEverywhere(key); };
  const setSessMode = (mode, key, currentData) => {
    if (mode !== 'persist' && mode !== 'tab' && mode !== 'off') mode = 'persist';
    const prev = sessMode;
    sessMode = mode;
    try { if (typeof localStorage !== 'undefined') localStorage.setItem(SESS_MODE_KEY, sessMode); } catch (e) {}
    if (key) {
      _clearKeyEverywhere(key);
      if (sessMode !== 'off' && currentData !== undefined) sessSave(key, currentData);
    }
    if (prev !== sessMode && typeof CustomEvent === 'function' && typeof window !== 'undefined') {
      try { window.dispatchEvent(new CustomEvent('nanojsllm:sessionmode', { detail: { mode: sessMode } })); } catch (e) {}
    }
    return sessMode;
  };
  const bindLifecycleSave = (getSnapshotFn, key) => {
    if (typeof document === 'undefined' || typeof getSnapshotFn !== 'function') return () => {};
    const flush = () => { if (sessMode !== 'off') sessSave(key, getSnapshotFn()); };
    const onVis = () => { if (document.visibilityState === 'hidden') flush(); };
    document.addEventListener('visibilitychange', onVis);
    document.addEventListener('freeze', flush);
    if (typeof window !== 'undefined') {
      window.addEventListener('pagehide', flush);
      window.addEventListener('beforeunload', flush);
    }
    return () => {
      document.removeEventListener('visibilitychange', onVis);
      document.removeEventListener('freeze', flush);
      if (typeof window !== 'undefined') {
        window.removeEventListener('pagehide', flush);
        window.removeEventListener('beforeunload', flush);
      }
    };
  };
  const holdWakeLock = async () => {
    if (sessMode === 'off') return false;
    try {
      if (typeof navigator !== 'undefined' && navigator.wakeLock && typeof navigator.wakeLock.request === 'function') {
        if (!_wakeLock) {
          _wakeLock = await navigator.wakeLock.request('screen');
          _wakeLock.addEventListener('release', () => { _wakeLock = null; });
        }
        return true;
      }
    } catch (e) {}
    return false;
  };
  const releaseWakeLock = async () => {
    try {
      if (_wakeLock) { const wl = _wakeLock; _wakeLock = null; await wl.release(); }
    } catch (e) {}
  };

  G.NanoSession = {
    getMode: () => sessMode,
    setMode: setSessMode,
    save: sessSave,
    load: sessLoad,
    clear: sessClear,
    bindLifecycle: bindLifecycleSave,
    holdWakeLock: holdWakeLock,
    releaseWakeLock: releaseWakeLock
  };

  G.NanoI18n = { LANGS: LANGS, KEYS: KEYS, D: D, resolveLang: resolveLang, get: () => active, pref: () => pref, set: set, t: t, apply: apply, mountSelect: mountSelect };
  if (typeof module !== 'undefined' && module.exports) module.exports = G.NanoI18n;
})(typeof self !== 'undefined' ? self : typeof window !== 'undefined' ? window : typeof globalThis !== 'undefined' ? globalThis : this);

/* NJFP1.eyJhdXRob3JzIjpbImtrOTI4N2xvIiwiUGhvZW5peF9BUFQiXSwiYnVpbGRfaWQiOiIwOGZjYjlkODU3ZTkyMGJjNDNiMDE4ZGZjYWYxMWRlZiIsImNvbnRlbnRfc2hhMjU2IjoiOGVjYjQ0NThiYjg0YWNkNjgxODIwZWY5ZmQzY2E3ZWRjYWQyZWI5MmRhZWY0M2E5NGUzYzhmM2VjYzE1NjkzZCIsImZpbGUiOiJpMThuLmpzIiwiZm9ybWF0IjoibmFub2pzbGxtLXByb3ZlbmFuY2UtdjEiLCJwdWJsaWNfa2V5IjoiZjM2YWU5MzRkOGUwYzZiNTg1ZDlhZThlMzIyYzc2ZDZiMjIxNjMxZjQ0ZGJhMzI3MjcyZDMwODE3NDFmZmRlNiIsInNpZ25hdHVyZSI6IjM3NDk4MGU5N2QzMTc5MDZiNzA4NThiMTI4Yzg4MTlmNGU1OTk2YWM2MGZmZjNlYmJiN2ExZjBlMzNhNTc2YmQ2YjRjZTBjMzBkOWQ0NTc1N2M3ODRkZWY3MzM2YjFjMGE2ODNlYTNhNzJhZjk3Mzc5YWE4MDJjY2Q3YWVlMDBjIn0 */
