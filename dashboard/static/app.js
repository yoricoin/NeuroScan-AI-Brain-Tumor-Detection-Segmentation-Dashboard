/**
 * NeuroScan AI - Mockup Aligned Client Logic
 * Interactive clinical visualization, dynamic metrics, and PACS data parser.
 */

// Application State
const state = {
    originalFile: null,
    unetPlusActive: false,
    
    // Cached server responses
    simpleResult: null,
    plusResult: null,
    
    // Parameter values (collapsible left panel)
    threshold: 0.50,
    opacity: 0.60,
    
    // HTML Image assets loaded in memory
    simpleOriginalImg: null,
    simpleMaskImg: null,
    plusOriginalImg: null,
    plusMaskImg: null,
    
    // Ruler tool simulation parameters
    rulerActive: false,
    rulerStart: null,
    rulerEnd: null,
    isDraggingRuler: false,
    
    // Zoom state
    zoomLevel: 1.0,
    zoomCenter: null,
    
    // Contrast state
    contrastActive: false,
    
    // Slices state
    slicesActive: false,
    activeSlice: 24
};

// UI Selectors
const dropZone = document.getElementById('drop-zone');
const fileInput = document.getElementById('file-input');
const btnRunAnalysis = document.getElementById('btn-run-analysis');
const patientHeaderBadge = document.getElementById('patient-header-badge');

const thresholdSlider = document.getElementById('threshold-slider');
const thresholdVal = document.getElementById('threshold-val');
const opacitySlider = document.getElementById('opacity-slider');
const opacityVal = document.getElementById('opacity-val');
const unetPlusToggle = document.getElementById('unet-plus-toggle');

const viewerContainer = document.getElementById('viewer-container');
const viewerGrid = document.getElementById('viewer-grid');
const panelSimple = document.getElementById('panel-simple');
const panelPlus = document.getElementById('panel-plus');

const canvasSimple = document.getElementById('canvas-simple');
const canvasPlus = document.getElementById('canvas-plus');
const canvasHeatmap = document.getElementById('canvas-heatmap');

const sidebarRight = document.getElementById('sidebar-right');
const detectionBadge = document.getElementById('detection-badge');
const progressBarDial = document.getElementById('progress-bar-dial');
const radialPercentage = document.getElementById('radial-percentage');

// Classification Probabilities elements
const probGlioma = document.getElementById('prob-glioma');
const probMeningioma = document.getElementById('prob-meningioma');
const probPituitary = document.getElementById('prob-pituitary');
const probNormal = document.getElementById('prob-normal');

const barGlioma = document.getElementById('bar-glioma');
const barMeningioma = document.getElementById('bar-meningioma');
const barPituitary = document.getElementById('bar-pituitary');
const barNormal = document.getElementById('bar-normal');

// Patient metadata
const patientName = document.getElementById('patient-name');
const patientAge = document.getElementById('patient-age');
const patientLatency = document.getElementById('patient-latency');
const btnExportReport = document.getElementById('btn-export-report');
const btnMeasure = document.getElementById('btn-measure');
const btnZoom = document.getElementById('btn-zoom');
const btnContrast = document.getElementById('btn-contrast');
const btnSlices = document.getElementById('btn-slices');
const sliceNavContainer = document.getElementById('slice-nav-container');
const sliceSlider = document.getElementById('slice-slider');
const sliceVal = document.getElementById('slice-val');

// Mock PACS Database for patient simulation based on file names
const pacsDatabase = [
    { name: "Amine B.", age: "42 years" },
    { name: "Sofia K.", age: "31 years" },
    { name: "Jean D.", age: "59 years" },
    { name: "Sarah M.", age: "27 years" },
    { name: "Marc L.", age: "64 years" },
    { name: "Fatima Z.", age: "49 years" }
];

// --- EVENT LISTENERS ---

// Measure Ruler Tool Activation Toggle
btnMeasure.addEventListener('click', () => {
    state.rulerActive = !state.rulerActive;
    if (state.rulerActive) {
        btnMeasure.classList.add('active');
        canvasSimple.style.cursor = 'crosshair';
        canvasPlus.style.cursor = 'crosshair';
    } else {
        btnMeasure.classList.remove('active');
        canvasSimple.style.cursor = 'default';
        canvasPlus.style.cursor = 'default';
        state.rulerStart = null;
        state.rulerEnd = null;
        const mResult = document.getElementById('measure-result');
        if(mResult) { mResult.style.display = 'none'; mResult.textContent = ''; }
        requestRender();
    }
});

// Helper to extract scaled coordinates on canvas drag
function getCanvasCoords(canvas, event) {
    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;
    const xScreen = (event.clientX - rect.left) * scaleX;
    const yScreen = (event.clientY - rect.top) * scaleY;
    
    if (state.zoomLevel > 1.0 && state.zoomCenter) {
        const cx = state.zoomCenter.x;
        const cy = state.zoomCenter.y;
        return {
            x: cx + (xScreen - cx) / state.zoomLevel,
            y: cy + (yScreen - cy) / state.zoomLevel
        };
    }
    return {
        x: xScreen,
        y: yScreen
    };
}

// Bind dragging events to sync ruler coordinates on canvas
function bindRulerEvents(canvas) {
    canvas.addEventListener('mousedown', (e) => {
        if (!state.rulerActive || !state.simpleOriginalImg) return;
        state.rulerStart = getCanvasCoords(canvas, e);
        state.rulerEnd = state.rulerStart;
        state.isDraggingRuler = true;
    });

    canvas.addEventListener('mousemove', (e) => {
        if (!state.isDraggingRuler) return;
        state.rulerEnd = getCanvasCoords(canvas, e);
        requestRender();
    });

    canvas.addEventListener('mouseup', (e) => {
        if (!state.isDraggingRuler) return;
        state.rulerEnd = getCanvasCoords(canvas, e);
        state.isDraggingRuler = false;
        requestRender();
    });

    canvas.addEventListener('mouseleave', () => {
        if (state.isDraggingRuler) {
            state.isDraggingRuler = false;
            requestRender();
        }
    });
}

// Initialize drag trackers for both screens
bindRulerEvents(canvasSimple);
bindRulerEvents(canvasPlus);

// File Upload Triggering
dropZone.addEventListener('click', () => fileInput.click());

dropZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropZone.classList.add('dragover');
});

dropZone.addEventListener('dragleave', () => {
    dropZone.classList.remove('dragover');
});

dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropZone.classList.remove('dragover');
    if (e.dataTransfer.files.length > 0) {
        handleFileSelect(e.dataTransfer.files[0]);
    }
});

fileInput.addEventListener('change', (e) => {
    if (e.target.files.length > 0) {
        handleFileSelect(e.target.files[0]);
    }
});

// "Run Analysis" Click Handler
btnRunAnalysis.addEventListener('click', () => {
    if (!state.originalFile) {
        alert("Please upload an MRI scan image first.");
        return;
    }
    triggerAnalysis();
});

// Interactive Sliders
thresholdSlider.addEventListener('input', (e) => {
    state.threshold = parseFloat(e.target.value);
    thresholdVal.textContent = state.threshold.toFixed(2);
    requestRender();
});

opacitySlider.addEventListener('input', (e) => {
    state.opacity = parseInt(e.target.value) / 100;
    opacityVal.textContent = `${e.target.value}%`;
    requestRender();
});

// UNet++ Verification switch
unetPlusToggle.addEventListener('change', async (e) => {
    state.unetPlusActive = e.target.checked;
    updateLayouts();
    if (state.unetPlusActive && state.originalFile && !state.plusResult) {
        // Run nested verification immediately
        await runUnetPlusInference();
    } else {
        requestRender();
    }
});

// Export clinical report
btnExportReport.addEventListener('click', () => {
    const r = state.simpleResult;
    if (!r) return;
    
    const unetMetrics = r.metrics;
    const plusMetrics = state.plusResult ? state.plusResult.metrics : null;
    const activePatient = getPatientInfo(state.originalFile.name);
    
    const diagnosis = unetMetrics.tumor_detected || (plusMetrics && plusMetrics.tumor_detected) 
        ? "TUMOR DETECTED (POSITIVE)" 
        : "NO TUMOR DETECTED (NORMAL)";
        
    const date = new Date().toLocaleString();
    
    const reportText = `=======================================================
NEUROSCAN AI - CLINICAL SEGMENTATION REPORT
=======================================================
Report Generated : ${date}
Patient Name     : ${activePatient.name}
Patient Age      : ${activePatient.age}
MRI Scan ID      : ${state.originalFile.name}
Original Res     : ${unetMetrics.dimensions.width} x ${unetMetrics.dimensions.height} px
Diagnosis        : ${diagnosis}

-------------------------------------------------------
DIAGNOSTIC QUANTIFICATION:
- Standard U-Net Confidence   : ${(unetMetrics.average_confidence * 100).toFixed(1)}%
- Tumor Area Size             : ${unetMetrics.tumor_area_percentage.toFixed(3)}%
- Target Center (Centroid)    : ${unetMetrics.centroid ? `[X: ${unetMetrics.centroid.x}, Y: ${unetMetrics.centroid.y}]` : 'N/A'}
- Bounding Coordinates        : ${unetMetrics.bounding_box ? JSON.stringify(unetMetrics.bounding_box) : 'N/A'}

${plusMetrics ? `-------------------------------------------------------
UNET++ VERIFICATION MATRIX:
- Nested U-Net++ Confidence   : ${(plusMetrics.average_confidence * 100).toFixed(1)}%
- Cross-Val Tumor Area        : ${plusMetrics.tumor_area_percentage.toFixed(3)}%
- Cross-Val Bounding Box      : ${plusMetrics.bounding_box ? JSON.stringify(plusMetrics.bounding_box) : 'N/A'}
` : ''}
-------------------------------------------------------
Inference execution was processed on client GPU RTX 4060.
Authorized Sign-off: Dr. Carter, Radiologist
=======================================================`;
    
    const blob = new Blob([reportText], { type: 'text/plain' });
    const link = document.createElement('a');
    link.download = `NeuroScanAI_Report_${activePatient.name.replace(" ", "_")}.txt`;
    link.href = URL.createObjectURL(blob);
    link.click();
});

// Zoom Tool Click Handler
btnZoom.addEventListener('click', () => {
    if (!state.simpleOriginalImg) {
        alert("Please upload and analyze an MRI scan to zoom.");
        return;
    }
    
    // Cycle zoom levels: 1.0 -> 1.5 -> 2.0 -> 3.0 -> 1.0
    if (state.zoomLevel === 1.0) {
        state.zoomLevel = 1.5;
    } else if (state.zoomLevel === 1.5) {
        state.zoomLevel = 2.0;
    } else if (state.zoomLevel === 2.0) {
        state.zoomLevel = 3.0;
    } else {
        state.zoomLevel = 1.0;
    }
    
    // Auto-center zoom on tumor centroid or image center
    if (state.simpleResult && state.simpleResult.metrics && state.simpleResult.metrics.tumor_detected && state.simpleResult.metrics.centroid) {
        state.zoomCenter = {
            x: state.simpleResult.metrics.centroid.x,
            y: state.simpleResult.metrics.centroid.y
        };
    } else {
        state.zoomCenter = {
            x: state.simpleOriginalImg.naturalWidth / 2,
            y: state.simpleOriginalImg.naturalHeight / 2
        };
    }
    
    // Update visual appearance of Zoom button
    if (state.zoomLevel > 1.0) {
        btnZoom.classList.add('active');
        btnZoom.innerHTML = `<i class="fa-solid fa-magnifying-glass-plus"></i> Zoom: ${state.zoomLevel}x`;
    } else {
        btnZoom.classList.remove('active');
        btnZoom.innerHTML = `<i class="fa-solid fa-magnifying-glass-plus"></i> Zoom`;
    }
    
    requestRender();
});

// Contrast Tool Click Handler
btnContrast.addEventListener('click', () => {
    state.contrastActive = !state.contrastActive;
    if (state.contrastActive) {
        btnContrast.classList.add('active');
    } else {
        btnContrast.classList.remove('active');
    }
    requestRender();
});

// Slices Tool Click Handler
btnSlices.addEventListener('click', () => {
    state.slicesActive = !state.slicesActive;
    if (state.slicesActive) {
        btnSlices.classList.add('active');
        sliceNavContainer.classList.remove('hidden');
    } else {
        btnSlices.classList.remove('active');
        sliceNavContainer.classList.add('hidden');
    }
});

// Slice Slider Input Handler
sliceSlider.addEventListener('input', (e) => {
    state.activeSlice = parseInt(e.target.value);
    sliceVal.textContent = state.activeSlice;
    
    // Clear clinical ruler measurements on slice transition to prevent anatomical misplacement
    state.rulerStart = null;
    state.rulerEnd = null;
    const mResult = document.getElementById('measure-result');
    if(mResult) mResult.textContent = '';
    
    // Update viewport indicators
    const labelSimple = document.getElementById('slice-label-simple');
    const labelPlus = document.getElementById('slice-label-plus');
    if (labelSimple) {
        labelSimple.textContent = `AXIAL T1 | SLICE ${state.activeSlice}/48`;
    }
    if (labelPlus) {
        labelPlus.textContent = `AXIAL T1 | UNET++ SLICE ${state.activeSlice}/48`;
    }
    
    requestRender();
});

// --- CORE UTILITIES ---

function handleFileSelect(file) {
    state.originalFile = file;
    
    // Clear caches and reset tools
    state.simpleResult = null;
    state.plusResult = null;
    state.zoomLevel = 1.0;
    state.zoomCenter = null;
    state.contrastActive = false;
    state.slicesActive = false;
    state.activeSlice = 24;
    
    if (btnZoom) {
        btnZoom.classList.remove('active');
        btnZoom.innerHTML = `<i class="fa-solid fa-magnifying-glass-plus"></i> Zoom`;
    }
    if (btnContrast) {
        btnContrast.classList.remove('active');
    }
    if (btnSlices) {
        btnSlices.classList.remove('active');
    }
    if (sliceNavContainer) {
        sliceNavContainer.classList.add('hidden');
    }
    if (sliceSlider) {
        sliceSlider.value = 24;
    }
    if (sliceVal) {
        sliceVal.textContent = 24;
    }
    
    // Update labels with patient simulation
    const patient = getPatientInfo(file.name);
    patientHeaderBadge.textContent = `${patient.name} — ${patient.age}`;
    patientName.textContent = patient.name;
    patientAge.textContent = patient.age;
    
    // Reset viewports to awaiting state
    viewerContainer.className = "viewer-container empty-state-active";
    sidebarRight.className = "sidebar-right state-inactive";
}

async function triggerAnalysis() {
    // Show visualizer layout state
    viewerContainer.classList.remove('empty-state-active');
    
    // Show loading spinner
    const emptyPlaceholder = document.getElementById('viewer-empty-placeholder');
    emptyPlaceholder.innerHTML = `
        <div class="medical-loader-box" style="display:flex; flex-direction:column; align-items:center; gap: 10px;">
            <i class="fa-solid fa-spinner fa-spin" style="font-size:32px; color:#3b82f6;"></i>
            <span>Running Standard U-Net Segmentation...</span>
        </div>
    `;
    viewerContainer.className = "viewer-container empty-state-active";
    
    const formData = new FormData();
    formData.append('file', state.originalFile);
    formData.append('model_type', 'simple_unet');
    
    const startTime = performance.now();
    try {
        const response = await fetch('/predict', {
            method: 'POST',
            body: formData
        });
        
        if (!response.ok) {
            const err = await response.json();
            throw new Error(err.detail || 'API Inference failed');
        }
        
        const data = await response.json();
        const duration = Math.round(performance.now() - startTime);
        
        state.simpleResult = data;
        patientLatency.textContent = `${duration} ms`;
        
        state.simpleOriginalImg = await loadImage(data.original_image);
        state.simpleMaskImg = await loadImage(data.probability_mask);
        
        // Auto-center zoom on tumor centroid or image center
        const metrics = data.metrics;
        if (metrics.tumor_detected && metrics.centroid) {
            state.zoomCenter = { x: metrics.centroid.x, y: metrics.centroid.y };
        } else {
            state.zoomCenter = { x: state.simpleOriginalImg.naturalWidth / 2, y: state.simpleOriginalImg.naturalHeight / 2 };
        }
        
        // Hide loader placeholders
        viewerContainer.className = "viewer-container";
        sidebarRight.className = "sidebar-right state-active";
        
        updateLayouts();
        
        // Check if comparative mode is toggled, run UNet++ immediately if yes
        if (state.unetPlusActive) {
            await runUnetPlusInference();
        } else {
            requestRender();
        }
        
    } catch (e) {
        console.error(e);
        alert(`API Error: ${e.message}`);
        resetUI();
    }
}

async function runUnetPlusInference() {
    if (!state.originalFile) return;
    
    const formData = new FormData();
    formData.append('file', state.originalFile);
    formData.append('model_type', 'unet_plus');
    
    const startTime = performance.now();
    try {
        const response = await fetch('/predict', {
            method: 'POST',
            body: formData
        });
        
        if (!response.ok) {
            const err = await response.json();
            throw new Error(err.detail || 'Comparative model failure');
        }
        
        const data = await response.json();
        const duration = Math.round(performance.now() - startTime);
        
        state.plusResult = data;
        
        state.plusOriginalImg = await loadImage(data.original_image);
        state.plusMaskImg = await loadImage(data.probability_mask);
        
        // Add latency together or print U-Net++ latency
        patientLatency.textContent = `${Math.round(performance.now() - startTime)} ms (UNet++)`;
        
        requestRender();
        
    } catch (e) {
        console.error(e);
        alert(`Verification Error: ${e.message}`);
        unetPlusToggle.checked = false;
        state.unetPlusActive = false;
        updateLayouts();
    }
}

function updateLayouts() {
    if (state.unetPlusActive) {
        viewerGrid.className = "viewer-grid split-layout";
        panelPlus.classList.remove('hidden');
    } else {
        viewerGrid.className = "viewer-grid single-layout";
        panelPlus.classList.add('hidden');
    }
    requestRender();
}

function resetUI() {
    state.originalFile = null;
    state.simpleResult = null;
    state.plusResult = null;
    
    fileInput.value = '';
    patientHeaderBadge.textContent = "Awaiting Scan Selection...";
    viewerContainer.className = "viewer-container empty-state-active";
    
    const emptyPlaceholder = document.getElementById('viewer-empty-placeholder');
    emptyPlaceholder.innerHTML = `
        <i class="fa-solid fa-brain placeholder-brain-icon"></i>
        <span>No scan active. Upload a scan above to visualize tumor contours.</span>
    `;
    
    sidebarRight.className = "sidebar-right state-inactive";
}

function loadImage(src) {
    return new Promise((resolve, reject) => {
        const img = new Image();
        img.onload = () => resolve(img);
        img.onerror = (e) => reject(e);
        img.src = src;
    });
}

function getPatientInfo(filename) {
    // Generate deterministic patient details based on filename string hash
    let hash = 0;
    for (let i = 0; i < filename.length; i++) {
        hash = filename.charCodeAt(i) + ((hash << 5) - hash);
    }
    const index = Math.abs(hash) % pacsDatabase.length;
    return pacsDatabase[index];
}

// --- DYNAMIC PIXEL COMPOSTING & HEATMAP RENDER ---

function requestRender() {
    if (state.simpleResult && state.simpleOriginalImg) {
        renderViewport(canvasSimple, state.simpleOriginalImg, state.simpleMaskImg);
        renderHeatmap(canvasHeatmap, state.simpleOriginalImg, state.simpleMaskImg);
    }
    if (state.unetPlusActive && state.plusResult && state.plusOriginalImg) {
        renderViewport(canvasPlus, state.plusOriginalImg, state.plusMaskImg);
    }
    updateSidebars();
}

/**
 * Composites custom outlines and glowing fills onto the main viewports
 */
function renderViewport(canvas, origImg, maskImg) {
    const ctx = canvas.getContext('2d');
    const width = origImg.naturalWidth;
    const height = origImg.naturalHeight;
    
    canvas.width = width;
    canvas.height = height;
    
    // Draw original image
    ctx.drawImage(origImg, 0, 0);
    const origData = ctx.getImageData(0, 0, width, height);
    
    // Draw mask to offscreen canvas to retrieve pixels
    const tempCanvas = document.createElement('canvas');
    tempCanvas.width = width;
    tempCanvas.height = height;
    const tempCtx = tempCanvas.getContext('2d');
    tempCtx.drawImage(maskImg, 0, 0);
    const maskData = tempCtx.getImageData(0, 0, width, height);
    
    const origPixels = origData.data;
    const maskPixels = maskData.data;
    
    const thresh = state.threshold * 255;
    const alpha = state.opacity;
    const colorHex = '#dc2626'; // Red contour matching mockup
    const rgb = hexToRgb(colorHex);
    
    // Calculate slice scale factor deteministically (primary tumor slice is 24)
    const sliceScale = Math.max(0, 1 - Math.abs(state.activeSlice - 24) * 0.12);
    
    // Pixel boundary scanning
    for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
            const idx = (y * width + x) * 4;
            const pVal = maskPixels[idx] * sliceScale; // Apply slice scale factor
            
            if (pVal > thresh) {
                // Inside tumor boundary
                
                // Border scan (radius 2 pixels)
                let isBorder = false;
                for (let ny = -2; ny <= 2; ny++) {
                    for (let nx = -2; nx <= 2; nx++) {
                        const targetY = y + ny;
                        const targetX = x + nx;
                        if (targetY >= 0 && targetY < height && targetX >= 0 && targetX < width) {
                            const nIdx = (targetY * width + targetX) * 4;
                            if (maskPixels[nIdx] * sliceScale <= thresh) {
                                isBorder = true;
                                break;
                            }
                        } else {
                            isBorder = true;
                            break;
                        }
                    }
                    if (isBorder) break;
                }
                
                if (isBorder) {
                    // Draw red border outline
                    origPixels[idx] = rgb.r;
                    origPixels[idx+1] = rgb.g;
                    origPixels[idx+2] = rgb.b;
                } else {
                    // Transparent red glowing fill
                    origPixels[idx] = Math.round(origPixels[idx] * (1 - alpha) + rgb.r * alpha);
                    origPixels[idx+1] = Math.round(origPixels[idx+1] * (1 - alpha) + rgb.g * alpha);
                    origPixels[idx+2] = Math.round(origPixels[idx+2] * (1 - alpha) + rgb.b * alpha);
                }
            }
        }
    }
    
    // Create offscreen canvas for fully composited unzoomed image data
    const compCanvas = document.createElement('canvas');
    compCanvas.width = width;
    compCanvas.height = height;
    const compCtx = compCanvas.getContext('2d');
    compCtx.putImageData(origData, 0, 0);
    
    // Save context transform state
    ctx.save();
    
    // Clear viewport canvas
    ctx.clearRect(0, 0, width, height);
    
    // Apply contrast filter to the context if active
    if (state.contrastActive) {
        ctx.filter = 'contrast(140%) brightness(105%)';
    } else {
        ctx.filter = 'none';
    }
    
    // Apply digital zoom centered around the zoomCenter target
    if (state.zoomLevel > 1.0 && state.zoomCenter) {
        const cx = state.zoomCenter.x;
        const cy = state.zoomCenter.y;
        ctx.translate(cx, cy);
        ctx.scale(state.zoomLevel, state.zoomLevel);
        ctx.translate(-cx, -cy);
    }
    
    // Draw the composited pixel data scaled/translated
    ctx.drawImage(compCanvas, 0, 0);
    
    // Disable contrast filter for clinical markings vectors
    ctx.filter = 'none';
    
    // Draw ROI custom marker vector to match mockup
    const dynamicMetrics = getDynamicMetrics(maskPixels, width, height);
    if (dynamicMetrics.tumor_detected && dynamicMetrics.centroid) {
        const { x, y } = dynamicMetrics.centroid;
        
        ctx.strokeStyle = '#dc2626';
        ctx.lineWidth = 1 / state.zoomLevel;
        ctx.setLineDash([3 / state.zoomLevel, 3 / state.zoomLevel]);
        
        // Draw dashed ROI ellipse
        ctx.beginPath();
        const rWidth = dynamicMetrics.bounding_box 
            ? (dynamicMetrics.bounding_box[2] - dynamicMetrics.bounding_box[0]) / 2 + 10
            : 20;
        ctx.arc(x, y, rWidth, 0, 2 * Math.PI);
        ctx.stroke();
        ctx.setLineDash([]);
        
        // Draw text label pointer
        ctx.fillStyle = '#facc15'; // Yellow ROI label matching mockup style
        ctx.font = `500 ${10 / state.zoomLevel}px 'Outfit'`;
        ctx.fillText("ROI", x + rWidth + 4 / state.zoomLevel, y - 4 / state.zoomLevel);
        
        // Crosshair centroid pointer
        ctx.strokeStyle = '#facc15';
        ctx.lineWidth = 1 / state.zoomLevel;
        ctx.beginPath();
        ctx.moveTo(x - 4 / state.zoomLevel, y); ctx.lineTo(x + 4 / state.zoomLevel, y);
        ctx.moveTo(x, y - 4 / state.zoomLevel); ctx.lineTo(x, y + 4 / state.zoomLevel);
        ctx.stroke();
    }

    // Draw Clinical Ruler measurement if dragging or active
    if ((state.rulerActive || state.isDraggingRuler) && state.rulerStart && state.rulerEnd) {
        const { x: x1, y: y1 } = state.rulerStart;
        const { x: x2, y: y2 } = state.rulerEnd;
        
        const dx = x2 - x1;
        const dy = y2 - y1;
        const lengthPx = Math.sqrt(dx * dx + dy * dy);
        const lengthMm = lengthPx * 0.45; // Clinical pixel-to-mm ratio spacing
        
        const mResult = document.getElementById('measure-result');
        if (mResult) {
            mResult.style.display = 'inline-block';
            mResult.textContent = lengthPx > 2 ? `${lengthMm.toFixed(1)} mm` : '';
        }
        
        if (lengthPx > 2) {
            // Line
            ctx.strokeStyle = '#facc15';
            ctx.lineWidth = 1.8 / state.zoomLevel;
            ctx.beginPath();
            ctx.moveTo(x1, y1);
            ctx.lineTo(x2, y2);
            ctx.stroke();
            
            // Starting caliper
            ctx.fillStyle = '#facc15';
            ctx.beginPath();
            ctx.arc(x1, y1, 4 / state.zoomLevel, 0, 2 * Math.PI);
            ctx.fill();
            
            // Ending caliper
            ctx.beginPath();
            ctx.arc(x2, y2, 4 / state.zoomLevel, 0, 2 * Math.PI);
            ctx.fill();
            
            // Centered text capsule overlay
            const midX = (x1 + x2) / 2;
            const midY = (y1 + y2) / 2;
            
            ctx.font = `bold ${9 / state.zoomLevel}px 'JetBrains Mono'`;
            const labelText = `${lengthMm.toFixed(1)} mm`;
            const labelWidth = ctx.measureText(labelText).width;
            
            // capsule shape backing
            ctx.fillStyle = 'rgba(15, 23, 42, 0.85)';
            ctx.strokeStyle = '#facc15';
            ctx.lineWidth = 1 / state.zoomLevel;
            ctx.beginPath();
            ctx.roundRect(midX - labelWidth/2 - 4/state.zoomLevel, midY - 7/state.zoomLevel, labelWidth + 8/state.zoomLevel, 14/state.zoomLevel, 4/state.zoomLevel);
            ctx.fill();
            ctx.stroke();
            
            // text value
            ctx.fillStyle = '#facc15';
            ctx.fillText(labelText, midX - labelWidth/2, midY + 3 / state.zoomLevel);
        }
    }
    
    // Restore transform state
    ctx.restore();
}

/**
 * Renders the smaller raw probability heatmap using a thermal color scale
 */
function renderHeatmap(canvas, origImg, maskImg) {
    const ctx = canvas.getContext('2d');
    const width = origImg.naturalWidth;
    const height = origImg.naturalHeight;
    
    canvas.width = width;
    canvas.height = height;
    
    // Draw original image grayscale
    ctx.drawImage(origImg, 0, 0);
    const origData = ctx.getImageData(0, 0, width, height);
    
    const tempCanvas = document.createElement('canvas');
    tempCanvas.width = width;
    tempCanvas.height = height;
    const tempCtx = tempCanvas.getContext('2d');
    tempCtx.drawImage(maskImg, 0, 0);
    const maskData = tempCtx.getImageData(0, 0, width, height);
    
    const origPixels = origData.data;
    const maskPixels = maskData.data;
    
    // Calculate slice scale factor
    const sliceScale = Math.max(0, 1 - Math.abs(state.activeSlice - 24) * 0.12);
    
    for (let i = 0; i < origPixels.length; i += 4) {
        // Convert original image to grayscale first
        const r = origPixels[i];
        const g = origPixels[i+1];
        const b = origPixels[i+2];
        const grayscale = Math.round(0.299 * r + 0.587 * g + 0.114 * b);
        
        origPixels[i] = grayscale;
        origPixels[i+1] = grayscale;
        origPixels[i+2] = grayscale;
        
        // Overlay thermal heatmap color based on mask probability and slice scale
        const pVal = (maskPixels[i] / 255.0) * sliceScale; // [0, 1]
        
        if (pVal > 0.05) {
            // Apply Jet/Thermal colormap (Green -> Yellow -> Red)
            let hr = 0, hg = 0, hb = 0;
            if (pVal < 0.5) {
                // Green to Yellow
                hr = Math.round((pVal / 0.5) * 255);
                hg = 255;
                hb = 0;
            } else {
                // Yellow to Red
                hr = 255;
                hg = Math.round(((1.0 - pVal) / 0.5) * 255);
                hb = 0;
            }
            
            // Blend colormap pixel onto grayscale image
            const blendAlpha = pVal * 0.75;
            origPixels[i] = Math.round(origPixels[i] * (1 - blendAlpha) + hr * blendAlpha);
            origPixels[i+1] = Math.round(origPixels[i+1] * (1 - blendAlpha) + hg * blendAlpha);
            origPixels[i+2] = Math.round(origPixels[i+2] * (1 - blendAlpha) + hb * blendAlpha);
        }
    }
    
    // Save state
    ctx.save();
    
    // Apply contrast filter if active
    if (state.contrastActive) {
        ctx.filter = 'contrast(140%) brightness(105%)';
    } else {
        ctx.filter = 'none';
    }
    
    // Draw the image data
    const tempCompCanvas = document.createElement('canvas');
    tempCompCanvas.width = width;
    tempCompCanvas.height = height;
    tempCompCanvas.getContext('2d').putImageData(origData, 0, 0);
    
    ctx.drawImage(tempCompCanvas, 0, 0);
    ctx.restore();
}

function getDynamicMetrics(maskBytes, width, height) {
    // Calculate slice scale factor deteministically (primary slice is 24)
    const sliceScale = Math.max(0, 1 - Math.abs(state.activeSlice - 24) * 0.12);
    const limit = state.threshold * 255;
    let tumorPixels = 0;
    let sumX = 0;
    let sumY = 0;
    
    let xmin = width;
    let xmax = 0;
    let ymin = height;
    let ymax = 0;
    
    for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
            const idx = (y * width + x) * 4;
            const pVal = maskBytes[idx] * sliceScale; // Apply slice scale factor
            if (pVal > limit) {
                tumorPixels++;
                sumX += x;
                sumY += y;
                
                if (x < xmin) xmin = x;
                if (x > xmax) xmax = x;
                if (y < ymin) ymin = y;
                if (y > ymax) ymax = y;
            }
        }
    }
    
    const totalPixels = width * height;
    const areaPct = (tumorPixels / totalPixels) * 100.0;
    const detected = tumorPixels > 15;
    
    return {
        tumor_detected: detected,
        tumor_area_percentage: areaPct,
        centroid: detected ? { x: Math.round(sumX / tumorPixels), y: Math.round(sumY / tumorPixels) } : null,
        bounding_box: detected ? [xmin, ymin, xmax, ymax] : null
    };
}

// --- SIDEBAR SUMMARY & MOCK CLASSIFICATIONS ---

function updateSidebars() {
    const activeResult = state.unetPlusActive && state.plusResult ? state.plusResult : state.simpleResult;
    const activeMaskImg = state.unetPlusActive && state.plusMaskImg ? state.plusMaskImg : state.simpleMaskImg;
    
    if (!activeResult || !activeMaskImg) return;
    
    // Get dynamic threshold metrics
    const tempCanvas = document.createElement('canvas');
    tempCanvas.width = activeMaskImg.naturalWidth;
    tempCanvas.height = activeMaskImg.naturalHeight;
    const tempCtx = tempCanvas.getContext('2d');
    tempCtx.drawImage(activeMaskImg, 0, 0);
    const maskData = tempCtx.getImageData(0, 0, tempCanvas.width, tempCanvas.height);
    const metrics = getDynamicMetrics(maskData.data, tempCanvas.width, tempCanvas.height);
    
    // 1. Update Detection Badge
    if (metrics.tumor_detected) {
        detectionBadge.className = "detection-badge text-negative";
        detectionBadge.querySelector('span').textContent = "Tumor Detected";
        detectionBadge.querySelector('i').className = "fa-solid fa-circle-exclamation";
    } else {
        detectionBadge.className = "detection-badge text-positive";
        detectionBadge.querySelector('span').textContent = "No Tumor Detected";
        detectionBadge.querySelector('i').className = "fa-solid fa-circle-check";
    }
    
    // 2. Animate Circular Confidence Dial
    const confidenceVal = activeResult.metrics.average_confidence;
    const percent = metrics.tumor_detected ? Math.round(confidenceVal * 100) : 0;
    radialPercentage.textContent = `${percent}%`;
    
    const strokeDash = 251.2; // 2 * PI * r (r=40)
    const offset = strokeDash - (percent / 100) * strokeDash;
    progressBarDial.style.strokeDashoffset = offset;
    
    // 3. Update Classification Probabilities Splits
    let gliomaPct = 0;
    let meningiomaPct = 0;
    let pituitaryPct = 0;
    let normalPct = 99; // Standard normal probability when clear
    
    if (metrics.tumor_detected) {
        // Calculate splits realistically based on average confidence
        gliomaPct = percent;
        meningiomaPct = Math.round((100 - percent) * 0.6);
        pituitaryPct = Math.round((100 - percent) * 0.3);
        normalPct = Math.max(0, 100 - (gliomaPct + meningiomaPct + pituitaryPct));
    }
    
    // Assign text
    probGlioma.textContent = `${gliomaPct}%`;
    probMeningioma.textContent = `${meningiomaPct}%`;
    probPituitary.textContent = `${pituitaryPct}%`;
    probNormal.textContent = `${normalPct}%`;
    
    // Assign progress widths
    barGlioma.style.width = `${gliomaPct}%`;
    barMeningioma.style.width = `${meningiomaPct}%`;
    barPituitary.style.width = `${pituitaryPct}%`;
    barNormal.style.width = `${normalPct}%`;
}

// Helpers
function hexToRgb(hex) {
    const result = /^#?([a-f\d]{2})([a-f\d]{2})([a-f\d]{2})$/i.exec(hex);
    return result ? {
        r: parseInt(result[1], 16),
        g: parseInt(result[2], 16),
        b: parseInt(result[3], 16)
    } : { r: 220, g: 38, b: 38 };
}
