import os
import re
import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# Optimize CPU threads for Hugging Face Spaces (typically 2 vCPUs)
cpus = os.cpu_count() or 2
torch.set_num_threads(min(4, cpus))

# 1. Detect device and load the fine-tuned model
# We make it smart: if the user runs this locally on their RTX 3050, we load in 4-bit.
# If they deploy it to Hugging Face Space (CPU-only), we attempt bfloat16 for speed, falling back to float32.
model_id = "skyfallonme/minicpm-2b-radio-liminal"

print("Checking available device...")
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Loading model on: {device.upper()}")

tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)

if device == "cuda":
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=quantization_config,
        device_map="auto",
        trust_remote_code=True
    )
else:
    # CPU fallback for Hugging Face free spaces - attempt bfloat16 for 2x speedup
    try:
        print("Attempting to load model in BFLOAT16 for faster CPU inference...")
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            device_map="cpu",
            torch_dtype=torch.bfloat16,
            trust_remote_code=True
        )
        print("Model loaded successfully in BFLOAT16!")
    except Exception as e:
        print(f"BFLOAT16 load failed: {e}. Falling back to FLOAT32...")
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            device_map="cpu",
            torch_dtype=torch.float32,
            trust_remote_code=True
        )

model.eval()

# 2. Chat logic that parses effect tags
def respond(message, chat_history):
    # Format conversation history for MiniCPM SFT
    messages = []
    for user_msg, assistant_msg in chat_history:
        messages.append({"role": "user", "content": user_msg})
        messages.append({"role": "assistant", "content": assistant_msg})
    messages.append({"role": "user", "content": message})
    
    # Apply standard tokenizer chat template
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    
    with torch.inference_mode():
        outputs = model.generate(
            **inputs, 
            max_new_tokens=70, 
            temperature=0.7, 
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )
    
    # Extract only the newly generated text
    response_ids = outputs[0][len(inputs["input_ids"][0]):]
    full_response = tokenizer.decode(response_ids, skip_special_tokens=True).strip()
    
    # Parse out the [effect: ...] tag if present
    effect_match = re.search(r"\[effect:\s*(\w+)\]", full_response)
    effect = "safe" # default effect
    clean_response = full_response
    
    if effect_match:
        effect = effect_match.group(1)
        # Remove the tag from the text shown to the player
        clean_response = re.sub(r"\[effect:\s*\w+\]", "", full_response).strip()
        
    chat_history.append((message, clean_response))
    
    # Return:
    # 1. Empty string to clear user textbox
    # 2. Updated chat history list
    # 3. The extracted effect name (which updates a hidden textbox)
    return "", chat_history, effect

# 3. HTML/JS code for the Three.js 3D viewport
# We write a complete browser-side WebGL application with procedural textures,
# PointerLock first-person movement, flickering ceiling lights, a jukebox radio,
# and an active listener checking for updates to the hidden Gradio "#effect-trigger" element.
three_js_code = """
<div id="canvas-container" style="width: 100%; height: 500px; position: relative; overflow: hidden; border-radius: 8px; border: 2px solid #3f3f46;">
    <div id="instructions" style="position: absolute; width: 100%; height: 100%; background-color: rgba(0,0,0,0.7); color: #e4e4e7; display: flex; flex-direction: column; justify-content: center; align-items: center; text-align: center; cursor: pointer; font-family: monospace; z-index: 10;">
        <span style="font-size: 24px; color: #facc15; font-weight: bold; margin-bottom: 10px; text-shadow: 0 0 10px rgba(250, 204, 21, 0.6);">📻 RADIO LIMINAL 3D 📻</span>
        <span style="font-size: 16px; letter-spacing: 1px;">CLICK SCREEN TO ENTER THE BACKROOMS</span>
        <p style="font-size: 12px; margin-top: 20px; color: #a1a1aa;">Controls: WASD / Arrow Keys to walk | Mouse to look around</p>
    </div>
    <div id="fallback-pause-btn" style="position: absolute; top: 20px; right: 20px; color: #e4e4e7; background: rgba(0,0,0,0.6); padding: 6px 10px; border-radius: 4px; font-family: monospace; cursor: pointer; display: none; z-index: 12; border: 1px solid #e4e4e7; font-size: 12px;">
        ⏸ PAUSE
    </div>
    <div id="jukebox-hud" style="position: absolute; bottom: 20px; left: 20px; color: #facc15; background: rgba(0,0,0,0.6); padding: 8px 12px; border-radius: 4px; font-family: monospace; display: none; z-index: 5; border: 1px solid #facc15;">
        🛜 SIGNAL DETECTED: Walk up to the glowing radio to transmit.
    </div>
    
    <!-- VHS scanlines and vignette style overlays -->
    <div class="vignette"></div>
    <div class="scanlines"></div>
    
    <canvas id="three-canvas" style="width: 100%; height: 100%; display: block;"></canvas>
</div>

<!-- Load Three.js and PointerLockControls from CDN -->
<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<script>
    // PointerLockControls implementation with Drag-to-Look fallback for cross-origin iframe security compatibility
    class PointerLockControls {
        constructor(camera, domElement) {
            this.camera = camera;
            this.domElement = domElement;
            this.isLocked = false;
            this.isFallbackActive = false;
            
            this.euler = new THREE.Euler(0, 0, 0, 'YXZ');
            this.minPolarAngle = 0;
            this.maxPolarAngle = Math.PI;
            
            this.isDragging = false;
            this.previousMousePosition = { x: 0, y: 0 };
            
            this.onMouseMove = this.onMouseMove.bind(this);
            this.onPointerlockChange = this.onPointerlockChange.bind(this);
            this.onPointerlockError = this.onPointerlockError.bind(this);
            
            this.onMouseDown = this.onMouseDown.bind(this);
            this.onMouseMoveFallback = this.onMouseMoveFallback.bind(this);
            this.onMouseUp = this.onMouseUp.bind(this);
            
            this.onTouchStart = this.onTouchStart.bind(this);
            this.onTouchMove = this.onTouchMove.bind(this);
            this.onTouchEnd = this.onTouchEnd.bind(this);
            
            this.connect();
        }
        
        onMouseMove(event) {
            if (this.isLocked === false) return;
            const movementX = event.movementX || 0;
            const movementY = event.movementY || 0;
            
            this.updateRotation(movementX, movementY);
        }
        
        updateRotation(movementX, movementY) {
            this.euler.setFromQuaternion(this.camera.quaternion);
            this.euler.y -= movementX * 0.0025;
            this.euler.x -= movementY * 0.0025;
            
            // Limit vertical rotation (cannot look straight down or up)
            this.euler.x = Math.max(-Math.PI / 2.2, Math.min(Math.PI / 2.2, this.euler.x));
            this.camera.quaternion.setFromEuler(this.euler);
        }
        
        onPointerlockChange() {
            const inst = document.getElementById('instructions');
            const fallbackBtn = document.getElementById('fallback-pause-btn');
            
            if (document.pointerLockElement === this.domElement) {
                this.isLocked = true;
                this.isFallbackActive = false;
                if (inst) inst.style.display = 'none';
                if (fallbackBtn) fallbackBtn.style.display = 'none';
            } else {
                this.isLocked = false;
                // If they paused by pressing Esc, show instructions
                if (!this.isFallbackActive) {
                    if (inst) inst.style.display = 'flex';
                    if (fallbackBtn) fallbackBtn.style.display = 'none';
                }
            }
        }
        
        onPointerlockError(event) {
            console.warn("Pointer lock request blocked or failed. Activating Drag-to-Look controls fallback.");
            this.startFallbackMode();
        }
        
        startFallbackMode() {
            this.isLocked = false;
            this.isFallbackActive = true;
            
            const inst = document.getElementById('instructions');
            if (inst) inst.style.display = 'none';
            
            const fallbackBtn = document.getElementById('fallback-pause-btn');
            if (fallbackBtn) fallbackBtn.style.display = 'block';
            
            const hud = document.getElementById('jukebox-hud');
            if (hud) {
                hud.style.display = 'block';
                hud.innerHTML = "ℹ️ DRAG SCREEN to look around | WASD to walk";
                hud.style.color = "#facc15";
                hud.style.borderColor = "#facc15";
            }
        }
        
        stopFallbackMode() {
            this.isFallbackActive = false;
            const inst = document.getElementById('instructions');
            if (inst) inst.style.display = 'flex';
            
            const fallbackBtn = document.getElementById('fallback-pause-btn');
            if (fallbackBtn) fallbackBtn.style.display = 'none';
        }
        
        lock() {
            // Actively start the game in fallback mode immediately so the user is not locked out
            this.isFallbackActive = true;
            this.isLocked = false;
            
            const inst = document.getElementById('instructions');
            if (inst) inst.style.display = 'none';
            
            const fallbackBtn = document.getElementById('fallback-pause-btn');
            if (fallbackBtn) fallbackBtn.style.display = 'block';
            
            // Try to acquire actual pointer lock in the background
            try {
                const promise = this.domElement.requestPointerLock();
                if (promise && typeof promise.catch === 'function') {
                    promise.catch((err) => {
                        console.warn("Pointer lock rejected:", err);
                        // Remain in fallback mode
                    });
                }
            } catch (err) {
                console.warn("Pointer lock failed to request:", err);
                // Remain in fallback mode
            }
        }
        
        onMouseDown(event) {
            if (this.isLocked || !this.isFallbackActive) return;
            this.isDragging = true;
            this.previousMousePosition = {
                x: event.clientX,
                y: event.clientY
            };
        }
        
        onMouseMoveFallback(event) {
            if (!this.isDragging || this.isLocked || !this.isFallbackActive) return;
            
            const deltaX = event.clientX - this.previousMousePosition.x;
            const deltaY = event.clientY - this.previousMousePosition.y;
            
            this.updateRotation(deltaX, deltaY);
            
            this.previousMousePosition = {
                x: event.clientX,
                y: event.clientY
            };
        }
        
        onMouseUp() {
            this.isDragging = false;
        }
        
        onTouchStart(event) {
            if (this.isLocked || !this.isFallbackActive) return;
            if (event.touches.length === 1) {
                this.isDragging = true;
                this.previousMousePosition = {
                    x: event.touches[0].clientX,
                    y: event.touches[0].clientY
                };
            }
        }
        
        onTouchMove(event) {
            if (!this.isDragging || this.isLocked || !this.isFallbackActive) return;
            if (event.touches.length === 1) {
                const deltaX = event.touches[0].clientX - this.previousMousePosition.x;
                const deltaY = event.touches[0].clientY - this.previousMousePosition.y;
                
                this.updateRotation(deltaX * 1.5, deltaY * 1.5);
                
                this.previousMousePosition = {
                    x: event.touches[0].clientX,
                    y: event.touches[0].clientY
                };
            }
        }
        
        onTouchEnd() {
            this.isDragging = false;
        }
        
        connect() {
            document.addEventListener('mousemove', this.onMouseMove);
            document.addEventListener('pointerlockchange', this.onPointerlockChange);
            document.addEventListener('pointerlockerror', this.onPointerlockError);
            
            this.domElement.addEventListener('mousedown', this.onMouseDown);
            document.addEventListener('mousemove', this.onMouseMoveFallback);
            document.addEventListener('mouseup', this.onMouseUp);
            
            this.domElement.addEventListener('touchstart', this.onTouchStart);
            document.addEventListener('touchmove', this.onTouchMove, { passive: false });
            this.domElement.addEventListener('touchend', this.onTouchEnd);
        }
    }

    // Initialize 3D Scene
    setTimeout(() => {
        const container = document.getElementById('canvas-container');
        const canvas = document.getElementById('three-canvas');
        const hud = document.getElementById('jukebox-hud');
        
        const scene = new THREE.Scene();
        scene.background = new THREE.Color(0x18181b);
        scene.fog = new THREE.FogExp2(0x18181b, 0.08);
        
        const camera = new THREE.PerspectiveCamera(75, container.clientWidth / container.clientHeight, 0.1, 1000);
        camera.position.set(0, 1.6, 0); // Eye-level height
        
        const renderer = new THREE.WebGLRenderer({ canvas: canvas, antialias: true });
        renderer.setSize(container.clientWidth, container.clientHeight);
        renderer.shadowMap.enabled = true;
        
        // Pass canvas to pointer lock controls (better browser focus handling)
        const controls = new PointerLockControls(camera, canvas);
        document.getElementById('instructions').addEventListener('click', () => {
            controls.lock();
        });
        const fallbackPauseBtn = document.getElementById('fallback-pause-btn');
        if (fallbackPauseBtn) {
            fallbackPauseBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                controls.stopFallbackMode();
            });
        }
        
        // Bounding boxes for collision detection
        const wallsList = [];
        
        // --- PROCEDURAL TEXTURES ---
        // 1. Wallpaper Texture (Sickly yellow striped)
        const wpCanvas = document.createElement('canvas');
        wpCanvas.width = 256;
        wpCanvas.height = 256;
        const wpCtx = wpCanvas.getContext('2d');
        wpCtx.fillStyle = '#dbca76';
        wpCtx.fillRect(0, 0, 256, 256);
        wpCtx.strokeStyle = '#bfae52';
        wpCtx.lineWidth = 2;
        // Draw vertical stripes
        for(let i = 0; i < 256; i += 32) {
            wpCtx.beginPath();
            wpCtx.moveTo(i, 0);
            wpCtx.lineTo(i, 256);
            wpCtx.stroke();
        }
        const wallTexture = new THREE.CanvasTexture(wpCanvas);
        wallTexture.wrapS = THREE.RepeatWrapping;
        wallTexture.wrapT = THREE.RepeatWrapping;
        wallTexture.repeat.set(1.5, 1.0);
        
        // 2. Carpet Texture (Moist dirty golden-brown)
        const cpCanvas = document.createElement('canvas');
        cpCanvas.width = 128;
        cpCanvas.height = 128;
        const cpCtx = cpCanvas.getContext('2d');
        cpCtx.fillStyle = '#8c7b4f';
        cpCtx.fillRect(0, 0, 128, 128);
        // Draw noise speckles
        for (let i = 0; i < 1500; i++) {
            cpCtx.fillStyle = Math.random() > 0.5 ? '#6c5e3a' : '#ad9c6c';
            cpCtx.fillRect(Math.random()*128, Math.random()*128, 1.5, 1.5);
        }
        const carpetTexture = new THREE.CanvasTexture(cpCanvas);
        carpetTexture.wrapS = THREE.RepeatWrapping;
        carpetTexture.wrapT = THREE.RepeatWrapping;
        carpetTexture.repeat.set(5, 5);

        // 3. Ceiling Grid Texture (Acoustic panels with water/mildew stains)
        const clCanvas = document.createElement('canvas');
        clCanvas.width = 256;
        clCanvas.height = 256;
        const clCtx = clCanvas.getContext('2d');
        clCtx.fillStyle = '#dcd7c0';
        clCtx.fillRect(0, 0, 256, 256);
        clCtx.strokeStyle = '#abada0';
        clCtx.lineWidth = 3;
        clCtx.strokeRect(0, 0, 256, 256);
        // Add water stain blobs
        for (let i = 0; i < 4; i++) {
            if (Math.random() > 0.4) {
                clCtx.fillStyle = 'rgba(105, 87, 59, 0.18)';
                clCtx.beginPath();
                clCtx.arc(Math.random()*256, Math.random()*256, Math.random()*30 + 10, 0, Math.PI*2);
                clCtx.fill();
            }
        }
        const ceilingTexture = new THREE.CanvasTexture(clCanvas);
        ceilingTexture.wrapS = THREE.RepeatWrapping;
        ceilingTexture.wrapT = THREE.RepeatWrapping;
        ceilingTexture.repeat.set(6, 6);

        // Materials
        const wallMat = new THREE.MeshStandardMaterial({ map: wallTexture, roughness: 0.9 });
        const carpetMat = new THREE.MeshStandardMaterial({ map: carpetTexture, roughness: 0.95 });
        const ceilingMat = new THREE.MeshStandardMaterial({ map: ceilingTexture, roughness: 0.8 });
        
        // --- BUILD MAZE CORRIDORS ---
        const wallGroup = new THREE.Group();
        scene.add(wallGroup);
        
        const hallwayWidth = 6;
        const wallHeight = 4;
        
        // Floor plane
        const floorGeo = new THREE.PlaneGeometry(100, 100);
        const floor = new THREE.Mesh(floorGeo, carpetMat);
        floor.rotation.x = -Math.PI / 2;
        floor.receiveShadow = true;
        scene.add(floor);
        
        // Ceiling plane
        const ceilingGeo = new THREE.PlaneGeometry(100, 100);
        const ceiling = new THREE.Mesh(ceilingGeo, ceilingMat);
        ceiling.rotation.x = Math.PI / 2;
        ceiling.position.y = wallHeight;
        scene.add(ceiling);
        
        // Grid walls builder (10x10 maze corridors)
        const wallGeometry = new THREE.BoxGeometry(hallwayWidth, wallHeight, 0.35);
        
        function addWall(x, z, rotate = false) {
            const wall = new THREE.Mesh(wallGeometry, wallMat);
            wall.position.set(x, wallHeight/2, z);
            if(rotate) wall.rotation.y = Math.PI/2;
            wall.castShadow = true;
            wall.receiveShadow = true;
            wallGroup.add(wall);
            
            // Register bounding boxes for collision checking (AABB)
            const wWidth = rotate ? 0.45 : hallwayWidth;
            const wDepth = rotate ? hallwayWidth : 0.45;
            wallsList.push({
                minX: x - wWidth / 2,
                maxX: x + wWidth / 2,
                minZ: z - wDepth / 2,
                maxZ: z + wDepth / 2
            });
        }
        
        // Generate repeating rooms
        for(let x = -24; x <= 24; x += hallwayWidth) {
            for(let z = -24; z <= 24; z += hallwayWidth) {
                // Randomly skip walls to create organic halls
                if(Math.random() > 0.45 && (x !== 0 || z !== 0)) {
                    addWall(x, z - hallwayWidth/2);
                }
                if(Math.random() > 0.45 && (x !== 0 || z !== 0)) {
                    addWall(x - hallwayWidth/2, z, true);
                }
            }
        }
        
        // Outer boundaries
        for(let i = -27; i <= 27; i += 6) {
            addWall(i, -27);
            addWall(i, 27);
            addWall(-27, i, true);
            addWall(27, i, true);
        }
        
        // --- RADIO (JUKEBOX) IN THE CENTER ---
        const radioGroup = new THREE.Group();
        radioGroup.position.set(0, 0.8, -4);
        scene.add(radioGroup);
        
        // Radio Body
        const radioBody = new THREE.Mesh(
            new THREE.BoxGeometry(0.8, 0.5, 0.4),
            new THREE.MeshStandardMaterial({ color: 0x7c2d12, roughness: 0.5 }) // wood brown (fixed JS comment)
        );
        radioGroup.add(radioBody);
        
        // Speaker Grill
        const radioGrill = new THREE.Mesh(
            new THREE.BoxGeometry(0.5, 0.3, 0.02),
            new THREE.MeshStandardMaterial({ color: 0xd97706 }) // gold grill (fixed JS comment)
        );
        radioGrill.position.set(0, 0, 0.2);
        radioGroup.add(radioGrill);
        
        // Glowing Dial
        const dialLight = new THREE.PointLight(0xf59e0b, 1.5, 3);
        dialLight.position.set(0, 0, 0.25);
        radioGroup.add(dialLight);
        
        const radioDial = new THREE.Mesh(
            new THREE.SphereGeometry(0.1, 8, 8),
            new THREE.MeshBasicMaterial({ color: 0xf59e0b })
        );
        radioDial.position.set(0, 0, 0.22);
        radioGroup.add(radioDial);

        // Prevent walking through the central radio
        wallsList.push({
            minX: -0.6,
            maxX: 0.6,
            minZ: -4.6,
            maxZ: -3.4
        });

        // --- LIGHTING ---
        // Fluorescent Tube Lights
        const lightGroup = new THREE.Group();
        scene.add(lightGroup);
        
        const numLights = 12;
        const lights = [];
        for(let i=0; i<numLights; i++) {
            const x = (Math.random() - 0.5) * 40;
            const z = (Math.random() - 0.5) * 40;
            
            // Light mesh (white box tube)
            const tube = new THREE.Mesh(
                new THREE.BoxGeometry(1.2, 0.05, 0.2),
                new THREE.MeshBasicMaterial({ color: 0xfffee0 })
            );
            tube.position.set(x, wallHeight - 0.05, z);
            scene.add(tube);
            
            const pl = new THREE.PointLight(0xfffee0, 0.8, 12);
            pl.position.set(x, wallHeight - 0.2, z);
            pl.castShadow = true;
            pl.shadow.mapSize.width = 256;
            pl.shadow.mapSize.height = 256;
            scene.add(pl);
            lights.push({ light: pl, tube: tube, originalY: pl.position.y });
        }

        // Ambient hum light
        const ambientLight = new THREE.AmbientLight(0xd9cc96, 0.35);
        scene.add(ambientLight);
        
        // --- CONTROLLER MOVEMENT ---
        const keys = { w: false, a: false, s: false, d: false };
        document.addEventListener('keydown', (e) => {
            if(e.key.toLowerCase() in keys) keys[e.key.toLowerCase()] = true;
        });
        document.addEventListener('keyup', (e) => {
            if(e.key.toLowerCase() in keys) keys[e.key.toLowerCase()] = false;
        });
        
        const velocity = new THREE.Vector3();
        const clock = new THREE.Clock();
        
        // --- AI STATE TRIGGERS / REALITY MORPH ---
        let currentEffect = "safe";
        let effectTimer = 0;
        
        // Environmental target values for smooth lerp transitions
        let targetFogColor = new THREE.Color(0x18181b);
        let targetFogDensity = 0.08;
        let targetAmbientColor = new THREE.Color(0xd9cc96);
        let targetWallScale = new THREE.Vector3(1.0, 1.0, 1.0);
        let targetWallColor = new THREE.Color(0xffffff);
        let targetWallEmissive = new THREE.Color(0x000000);
        let glitchMode = false;

        const observerTarget = document.querySelector("#effect-trigger textarea");
        if (observerTarget) {
            const observer = new MutationObserver(() => {
                const triggerText = observerTarget.value.trim().toLowerCase();
                if(triggerText && triggerText !== currentEffect) {
                    applyEffect(triggerText);
                }
            });
            observer.observe(observerTarget, { attributes: true, childList: true, characterData: true, subtree: true });
            
            // Fallback interval check for Gradio shadow DOMs
            setInterval(() => {
                const currentVal = observerTarget.value.trim().toLowerCase();
                if (currentVal && currentVal !== currentEffect) {
                    applyEffect(currentVal);
                }
            }, 500);
        }
        
        function applyEffect(effect) {
            currentEffect = effect;
            console.log("Applying environmental effect:", effect);
            glitchMode = false;
            
            if(effect === "narrow") {
                hud.style.display = 'block';
                hud.innerHTML = "⚠️ WARNING: HALLWAYS CONTRACTING...";
                hud.style.color = "#ef4444";
                hud.style.borderColor = "#ef4444";
                
                targetFogColor.setHex(0x050505);
                targetFogDensity = 0.16;
                targetAmbientColor.setHex(0x332a18);
                targetWallScale.set(0.65, 1.0, 0.65);
                targetWallColor.setHex(0x888888);
                targetWallEmissive.setHex(0x000000);
            } 
            else if(effect === "dream") {
                hud.style.display = 'block';
                hud.innerHTML = "💤 COZY BROADCAST: The walls are softening.";
                hud.style.color = "#a855f7";
                hud.style.borderColor = "#a855f7";
                
                targetFogColor.setHex(0x2e1065);
                targetFogDensity = 0.05;
                targetAmbientColor.setHex(0xd8b4fe);
                targetWallScale.set(1.0, 1.0, 1.0);
                targetWallColor.setHex(0xf472b6); // cozy pink walls
                targetWallEmissive.setHex(0x221122);
            }
            else if(effect === "glitch") {
                hud.style.display = 'block';
                hud.innerHTML = "📶 SIGNAL LOSS: Tracking error. Static incoming.";
                hud.style.color = "#e11d48";
                hud.style.borderColor = "#e11d48";
                glitchMode = true;
                
                targetFogColor.setHex(0x0a0a0a);
                targetFogDensity = 0.12;
                targetAmbientColor.setHex(0x220505);
                targetWallScale.set(1.0, 1.0, 1.0);
                targetWallColor.setHex(0xdd8888);
                targetWallEmissive.setHex(0x330000);
            }
            else {
                hud.style.display = 'none';
                
                targetFogColor.setHex(0x18181b);
                targetFogDensity = 0.08;
                targetAmbientColor.setHex(0xd9cc96);
                targetWallScale.set(1.0, 1.0, 1.0);
                targetWallColor.setHex(0xffffff);
                targetWallEmissive.setHex(0x000000);
            }
        }
        
        // Wall Bounding Box Collision Check
        function checkCollision(posX, posZ) {
            const r = 0.38; // Player collision radius
            for(let i = 0; i < wallsList.length; i++) {
                const w = wallsList[i];
                if(posX + r > w.minX && posX - r < w.maxX &&
                   posZ + r > w.minZ && posZ - r < w.maxZ) {
                    return true;
                }
            }
            return false;
        }

        // --- MAIN RENDER LOOP ---
        function animate() {
            requestAnimationFrame(animate);
            
            const delta = clock.getDelta();
            
            // 1. First-Person Physics & Collision boundary limits
            if (controls.isLocked || controls.isFallbackActive) {
                // Apply friction/drag
                velocity.x -= velocity.x * 10.0 * delta;
                velocity.z -= velocity.z * 10.0 * delta;
                
                // Get look-relative forward and right vectors
                const forward = new THREE.Vector3(0, 0, -1).applyQuaternion(camera.quaternion);
                forward.y = 0; // Lock on floor plane
                forward.normalize();
                
                const right = new THREE.Vector3(1, 0, 0).applyQuaternion(camera.quaternion);
                right.y = 0;
                right.normalize();
                
                // Combine keys into movement direction
                const moveDirection = new THREE.Vector3();
                if (keys.w) moveDirection.add(forward);
                if (keys.s) moveDirection.sub(forward);
                if (keys.a) moveDirection.sub(right);
                if (keys.d) moveDirection.add(right);
                moveDirection.normalize();
                
                if (keys.w || keys.s || keys.a || keys.d) {
                    velocity.x += moveDirection.x * 120.0 * delta;
                    velocity.z += moveDirection.z * 120.0 * delta;
                }
                
                // Calculate next potential steps
                const newX = camera.position.x + velocity.x * delta;
                const newZ = camera.position.z + velocity.z * delta;
                
                // Slide Collision Resolution: test X and Z steps separately
                if (!checkCollision(newX, camera.position.z)) {
                    camera.position.x = newX;
                }
                if (!checkCollision(camera.position.x, newZ)) {
                    camera.position.z = newZ;
                }
                
                // Boundary box locks (keep inside the maze)
                camera.position.x = Math.max(-26.5, Math.min(26.5, camera.position.x));
                camera.position.z = Math.max(-26.5, Math.min(26.5, camera.position.z));
            }
            
            // 2. Rotate radio mesh
            radioGroup.rotation.y += 0.005;
            radioGroup.position.y = 0.8 + Math.sin(clock.getElapsedTime() * 2) * 0.1;
            
            // 3. Proximity Check
            const distToRadio = camera.position.distanceTo(radioGroup.position);
            if(distToRadio < 3) {
                hud.style.display = 'block';
                if(currentEffect === "safe") {
                    hud.innerHTML = "🛜 BROADCAST CONNECTED: Chat panel unlocked.";
                    hud.style.color = "#22c55e";
                    hud.style.borderColor = "#22c55e";
                }
            } else if(currentEffect === "safe") {
                hud.style.display = 'none';
            }
            
            // 4. Smoothly Lerp Environmental Property Changes
            effectTimer += delta;
            
            scene.fog.color.lerp(targetFogColor, 0.05);
            scene.fog.density += (targetFogDensity - scene.fog.density) * 0.05;
            ambientLight.color.lerp(targetAmbientColor, 0.05);
            wallGroup.scale.lerp(targetWallScale, 0.05);
            wallMat.color.lerp(targetWallColor, 0.05);
            if (wallMat.emissive) wallMat.emissive.lerp(targetWallEmissive, 0.05);
            
            if(glitchMode) {
                // Glitch effect camera jitters and rapid lighting changes
                const jitter = Math.sin(effectTimer * 35) * 0.035;
                camera.position.x += jitter;
                
                if(Math.random() > 0.8) {
                    scene.background.copy(targetFogColor);
                } else if(Math.random() > 0.8) {
                    scene.background.setHex(0xe11d48);
                }
            } else {
                scene.background.lerp(targetFogColor, 0.05);
            }
            
            // 5. Fluorescent Light Flickering
            lights.forEach(l => {
                if(Math.random() > 0.985 || (currentEffect === "glitch" && Math.random() > 0.82)) {
                    l.light.intensity = 0.0;
                    l.tube.material.color.setHex(0x27272a);
                } else {
                    l.light.intensity = currentEffect === "narrow" ? 0.25 : 0.85;
                    l.tube.material.color.setHex(0xfffee0);
                }
            });
            
            renderer.render(scene, camera);
        }
        
        animate();
        
        // Handle window resizing
        window.addEventListener('resize', () => {
            const width = container.clientWidth;
            const height = container.clientHeight;
            camera.aspect = width / height;
            camera.updateProjectionMatrix();
            renderer.setSize(width, height);
        });
        
    }, 1000);
</script>
"""

# 4. Define the Gradio Interface layout
# Using glassmorphism, glowing amber lights, CRT styles, and modern aesthetics
custom_css = """
body {
    background-color: #0c0a09 !important;
    color: #e7e5e4 !important;
    font-family: 'IBM Plex Mono', monospace !important;
}
.gradio-container {
    max-width: 1200px !important;
    background-color: #0c0a09 !important;
    border: none !important;
}
#title-header {
    text-align: center;
    padding: 20px 0;
    margin-bottom: 20px;
    border-bottom: 1px dashed #e7e5e4;
}
#title-header h1 {
    font-size: 32px;
    font-weight: bold;
    color: #f59e0b;
    text-shadow: 0 0 10px rgba(245, 158, 11, 0.4);
    letter-spacing: 2px;
}
#title-header p {
    font-size: 14px;
    color: #a8a29e;
}
#chat-card {
    border: 1px solid #292524 !important;
    background-color: #1c1917 !important;
    border-radius: 8px !important;
    padding: 15px !important;
}
.chat-message {
    font-size: 14px !important;
}
/* Retro terminal style input box */
input[type="text"], textarea {
    background-color: #0c0a09 !important;
    border: 1px solid #f59e0b !important;
    color: #f59e0b !important;
    font-family: 'IBM Plex Mono', monospace !important;
}
#submit-btn {
    background: #7c2d12 !important;
    border: 1px solid #ea580c !important;
    color: #ffedd5 !important;
    font-weight: bold !important;
}
#submit-btn:hover {
    background: #9a3412 !important;
}

/* Vignette and scanlines CSS overlays for retro VHS Backrooms atmosphere */
.vignette {
    position: absolute;
    top: 0;
    left: 0;
    width: 100%;
    height: 100%;
    box-shadow: inset 0 0 90px rgba(0, 0, 0, 0.85);
    pointer-events: none;
    z-index: 4;
}
.scanlines {
    position: absolute;
    top: 0;
    left: 0;
    width: 100%;
    height: 100%;
    background: linear-gradient(
        rgba(18, 16, 16, 0) 50%,
        rgba(0, 0, 0, 0.18) 50%
    );
    background-size: 100% 4px;
    pointer-events: none;
    z-index: 3;
    opacity: 0.65;
}
"""

with gr.Blocks(css=custom_css, title="Radio Liminal 3D") as demo:

    
    with gr.Row(elem_id="title-header"):
        gr.Markdown(
            """
            # 📻 RADIO LIMINAL 3D 📻
            ### Broadcast Station from Level 0 of the Backrooms | Powered by fine-tuned MiniCPM
            """
        )
        
    with gr.Row():
        # Left side: The 3D Engine Viewport
        with gr.Column(scale=3):
            # Render the canvas
            gr.HTML(three_js_code)
            
            # Ambient Hum Audio Component
            gr.Markdown("🎧 *Enable ambient station audio below for full liminal immersion:*")
            audio_flicker = gr.Audio(
                value="https://actions.google.com/sounds/v1/science_fiction/retro_teleport.ogg",
                autoplay=True,
                loop=True,
                label="Liminal Frequency static"
            )
            
        # Right side: Chat panel with DJ Nostalgia
        with gr.Column(scale=2, elem_id="chat-card"):
            gr.Markdown("💬 **TRANSCEIVER CHAT DIRECT TO THE STATION**")
            chatbot = gr.Chatbot(height=380, elem_id="chat-history")
            
            with gr.Row():
                user_input = gr.Textbox(
                    placeholder="Type your message, memory or request here...",
                    show_label=False,
                    scale=4
                )
                submit_button = gr.Button("TRANSMIT", scale=1, elem_id="submit-btn")
                
            # Hidden text box to bridge python outputs to JavaScript Three.js events
            # This is how Python tells Javascript to contract walls, trigger glitches, etc.
            hidden_effect_trigger = gr.Textbox(
                value="safe",
                visible=False,
                elem_id="effect-trigger"
            )

    # Event Handlers
    submit_button.click(
        fn=respond,
        inputs=[user_input, chatbot],
        outputs=[user_input, chatbot, hidden_effect_trigger]
    )
    user_input.submit(
        fn=respond,
        inputs=[user_input, chatbot],
        outputs=[user_input, chatbot, hidden_effect_trigger]
    )

if __name__ == "__main__":
    demo.launch(share=True)
