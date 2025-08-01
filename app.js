// Face Recognition Authentication App
class FaceAuthApp {
    constructor() {
        this.isModelsLoaded = false;
        this.currentStream = null;
        this.faceDescriptor = null;
        this.users = this.loadUsers();
        this.currentUser = null;
        this.faceMatchingThreshold = 0.6;
        
        this.init();
    }

    async init() {
        this.setupEventListeners();
        this.checkLoginStatus();
        // Load models in background without blocking UI
        this.loadFaceApiModels();
    }

    // Load face-api.js models
    async loadFaceApiModels() {
        try {
            console.log('Loading face API models...');
            
            // Use a more reliable CDN path
            const modelPath = 'https://cdn.jsdelivr.net/npm/face-api.js@0.22.2/weights';
            
            await Promise.all([
                faceapi.nets.tinyFaceDetector.loadFromUri(modelPath),
                faceapi.nets.faceLandmark68Net.loadFromUri(modelPath),
                faceapi.nets.faceRecognitionNet.loadFromUri(modelPath)
            ]);
            
            this.isModelsLoaded = true;
            console.log('Face API models loaded successfully');
        } catch (error) {
            console.error('Error loading face API models:', error);
            this.isModelsLoaded = false;
            // Don't show error immediately, wait until user tries to use camera
        }
    }

    // Setup event listeners
    setupEventListeners() {
        // Registration events
        const startRegisterBtn = document.getElementById('start-register-camera');
        const captureRegisterBtn = document.getElementById('capture-register-face');
        const registerSubmitBtn = document.getElementById('register-submit');
        const registerNameInput = document.getElementById('register-name');

        if (startRegisterBtn) {
            startRegisterBtn.addEventListener('click', () => this.startCamera('register'));
        }
        if (captureRegisterBtn) {
            captureRegisterBtn.addEventListener('click', () => this.captureFace('register'));
        }
        if (registerSubmitBtn) {
            registerSubmitBtn.addEventListener('click', () => this.registerUser());
        }
        if (registerNameInput) {
            registerNameInput.addEventListener('input', () => this.validateRegistrationForm());
        }

        // Login events
        const startLoginBtn = document.getElementById('start-login-camera');
        const captureLoginBtn = document.getElementById('capture-login-face');

        if (startLoginBtn) {
            startLoginBtn.addEventListener('click', () => this.startCamera('login'));
        }
        if (captureLoginBtn) {
            captureLoginBtn.addEventListener('click', () => this.loginWithFace());
        }
    }

    // Check if user is already logged in
    checkLoginStatus() {
        const loggedInUser = sessionStorage.getItem('currentUser');
        if (loggedInUser) {
            this.currentUser = JSON.parse(loggedInUser);
            this.showDashboard();
        }
    }

    // Start camera for registration or login
    async startCamera(mode) {
        try {
            showLoading();
            
            // Check if models are loaded
            if (!this.isModelsLoaded) {
                this.showStatus(`${mode}-status`, 'Loading face recognition models...', 'info');
                // Wait for models to load
                let attempts = 0;
                while (!this.isModelsLoaded && attempts < 30) {
                    await new Promise(resolve => setTimeout(resolve, 1000));
                    attempts++;
                }
                
                if (!this.isModelsLoaded) {
                    throw new Error('Face recognition models failed to load');
                }
            }

            // Stop existing stream
            this.stopCamera();

            const video = document.getElementById(`${mode}-video`);
            const startButton = document.getElementById(`start-${mode}-camera`);
            const captureButton = document.getElementById(`capture-${mode}-face`);

            if (!video || !startButton || !captureButton) {
                throw new Error('Camera elements not found');
            }

            // Request camera access
            this.currentStream = await navigator.mediaDevices.getUserMedia({
                video: { 
                    width: { ideal: 640 },
                    height: { ideal: 480 },
                    facingMode: 'user'
                }
            });

            video.srcObject = this.currentStream;
            
            // Wait for video to be ready
            await new Promise((resolve, reject) => {
                video.onloadedmetadata = () => {
                    video.play().then(resolve).catch(reject);
                };
                video.onerror = reject;
            });

            startButton.textContent = 'Stop Camera';
            startButton.onclick = () => this.stopCamera(mode);
            captureButton.disabled = false;

            hideLoading();
            this.showStatus(`${mode}-status`, 'Camera started successfully. Position your face in the frame.', 'success');
            
            // Start face detection
            this.startFaceDetection(mode);

        } catch (error) {
            hideLoading();
            console.error('Camera access error:', error);
            
            let errorMessage = 'Unable to access camera. ';
            if (error.name === 'NotAllowedError') {
                errorMessage += 'Please allow camera permissions and try again.';
            } else if (error.name === 'NotFoundError') {
                errorMessage += 'No camera found on this device.';
            } else {
                errorMessage += 'Please check camera permissions and try again.';
            }
            
            this.showStatus(`${mode}-status`, errorMessage, 'error');
        }
    }

    // Stop camera
    stopCamera(mode = null) {
        if (this.currentStream) {
            this.currentStream.getTracks().forEach(track => track.stop());
            this.currentStream = null;
        }

        if (mode) {
            const video = document.getElementById(`${mode}-video`);
            const startButton = document.getElementById(`start-${mode}-camera`);
            const captureButton = document.getElementById(`capture-${mode}-face`);

            if (video) video.srcObject = null;
            if (startButton) {
                startButton.textContent = 'Start Camera';
                startButton.onclick = () => this.startCamera(mode);
            }
            if (captureButton) captureButton.disabled = true;

            // Clear face overlay
            const overlay = document.getElementById(`${mode}-overlay`);
            if (overlay) overlay.innerHTML = '';
        }
    }

    // Start face detection for live preview
    async startFaceDetection(mode) {
        const video = document.getElementById(`${mode}-video`);
        const overlay = document.getElementById(`${mode}-overlay`);

        if (!video || !overlay) return;

        const detectFaces = async () => {
            if (!this.currentStream || !this.isModelsLoaded) return;

            try {
                const detections = await faceapi.detectAllFaces(video, new faceapi.TinyFaceDetectorOptions({
                    inputSize: 320,
                    scoreThreshold: 0.5
                })).withFaceLandmarks().withFaceDescriptors();

                // Clear previous overlays
                overlay.innerHTML = '';

                if (detections.length === 1) {
                    // Single face detected - good
                    const detection = detections[0];
                    const box = detection.detection.box;
                    
                    // Scale to video display size
                    const scaleX = video.offsetWidth / video.videoWidth;
                    const scaleY = video.offsetHeight / video.videoHeight;
                    
                    const faceBox = document.createElement('div');
                    faceBox.className = 'face-detected';
                    faceBox.style.left = `${box.x * scaleX}px`;
                    faceBox.style.top = `${box.y * scaleY}px`;
                    faceBox.style.width = `${box.width * scaleX}px`;
                    faceBox.style.height = `${box.height * scaleY}px`;
                    
                    overlay.appendChild(faceBox);
                    
                    this.showStatus(`${mode}-status`, 'Face detected! You can now capture.', 'success');
                } else if (detections.length > 1) {
                    this.showStatus(`${mode}-status`, 'Multiple faces detected. Please ensure only one face is visible.', 'error');
                } else {
                    this.showStatus(`${mode}-status`, 'Position your face in the camera view.', 'info');
                }
            } catch (error) {
                console.error('Face detection error:', error);
            }

            // Continue detection if camera is still active
            if (this.currentStream) {
                setTimeout(detectFaces, 300);
            }
        };

        detectFaces();
    }

    // Capture face for registration
    async captureFace(mode) {
        if (!this.isModelsLoaded) {
            this.showStatus(`${mode}-status`, 'Face recognition models not loaded yet. Please wait.', 'error');
            return;
        }

        const video = document.getElementById(`${mode}-video`);
        const canvas = document.getElementById(`${mode}-canvas`);
        
        if (!video || !canvas) {
            this.showStatus(`${mode}-status`, 'Camera elements not found.', 'error');
            return;
        }

        const ctx = canvas.getContext('2d');
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
        ctx.drawImage(video, 0, 0);

        try {
            showLoading();
            
            const detections = await faceapi.detectAllFaces(canvas, new faceapi.TinyFaceDetectorOptions({
                inputSize: 320,
                scoreThreshold: 0.5
            })).withFaceLandmarks().withFaceDescriptors();

            hideLoading();

            if (detections.length === 0) {
                this.showStatus(`${mode}-status`, 'No face detected in the image. Please try again.', 'error');
                return;
            }

            if (detections.length > 1) {
                this.showStatus(`${mode}-status`, 'Multiple faces detected. Please ensure only one face is visible.', 'error');
                return;
            }

            // Store face descriptor
            this.faceDescriptor = detections[0].descriptor;
            
            if (mode === 'register') {
                this.showStatus('register-status', 'Face captured successfully! You can now register.', 'success');
                this.validateRegistrationForm();
            }

        } catch (error) {
            hideLoading();
            console.error('Face capture error:', error);
            this.showStatus(`${mode}-status`, 'Error processing face. Please try again.', 'error');
        }
    }

    // Register new user
    async registerUser() {
        const name = document.getElementById('register-name').value.trim();
        const email = document.getElementById('register-email').value.trim();

        if (!name) {
            this.showStatus('register-status', 'Please enter your name to register.', 'error');
            return;
        }

        if (!this.faceDescriptor) {
            this.showStatus('register-status', 'Please capture your face first.', 'error');
            return;
        }

        try {
            showLoading();

            // Check for duplicate faces
            const duplicate = this.findMatchingUser(this.faceDescriptor);
            if (duplicate) {
                hideLoading();
                this.showStatus('register-status', 'This face is already registered. Please use the login option.', 'error');
                return;
            }

            // Create new user
            const newUser = {
                id: Date.now().toString(),
                name: name,
                email: email || '',
                faceDescriptor: Array.from(this.faceDescriptor),
                registrationDate: new Date().toISOString()
            };

            this.users.push(newUser);
            this.saveUsers();

            hideLoading();
            this.showStatus('register-status', 'Registration successful! Redirecting to login...', 'success');
            
            // Clear form
            document.getElementById('register-name').value = '';
            document.getElementById('register-email').value = '';
            this.faceDescriptor = null;
            document.getElementById('register-submit').disabled = true;
            
            // Stop camera
            this.stopCamera('register');

            // Redirect to login after success
            setTimeout(() => {
                showPage('login-page');
            }, 2000);

        } catch (error) {
            hideLoading();
            console.error('Registration error:', error);
            this.showStatus('register-status', 'Registration failed. Please try again.', 'error');
        }
    }

    // Login with face recognition
    async loginWithFace() {
        await this.captureFace('login');
        
        if (!this.faceDescriptor) {
            return;
        }

        try {
            showLoading();

            // Find matching user
            const matchingUser = this.findMatchingUser(this.faceDescriptor);
            
            hideLoading();

            if (matchingUser) {
                this.currentUser = matchingUser;
                sessionStorage.setItem('currentUser', JSON.stringify(matchingUser));
                
                this.showStatus('login-status', `Welcome back, ${matchingUser.name}!`, 'success');
                
                // Stop camera and redirect
                this.stopCamera('login');
                setTimeout(() => {
                    this.showDashboard();
                }, 1500);
            } else {
                this.showStatus('login-status', 'Face not recognized. Please try again or register first.', 'error');
            }
        } catch (error) {
            hideLoading();
            console.error('Login error:', error);
            this.showStatus('login-status', 'Login failed. Please try again.', 'error');
        }
    }

    // Find matching user by face descriptor
    findMatchingUser(descriptor) {
        for (const user of this.users) {
            const storedDescriptor = new Float32Array(user.faceDescriptor);
            const distance = faceapi.euclideanDistance(descriptor, storedDescriptor);
            
            if (distance < this.faceMatchingThreshold) {
                return user;
            }
        }
        return null;
    }

    // Show dashboard
    showDashboard() {
        if (!this.currentUser) return;

        document.getElementById('dashboard-welcome').textContent = `Welcome, ${this.currentUser.name}!`;
        document.getElementById('user-name-display').textContent = this.currentUser.name;
        document.getElementById('user-email-display').textContent = this.currentUser.email || 'Not provided';
        document.getElementById('user-date-display').textContent = new Date(this.currentUser.registrationDate).toLocaleDateString();
        
        showPage('dashboard-page');
    }

    // Show admin panel
    showAdminPanel() {
        const usersList = document.getElementById('users-list');
        usersList.innerHTML = '';

        if (this.users.length === 0) {
            usersList.innerHTML = '<p class="text-center">No users registered yet.</p>';
            showPage('admin-page');
            return;
        }

        this.users.forEach(user => {
            const userCard = document.createElement('div');
            userCard.className = 'user-card';
            userCard.innerHTML = `
                <h4>${user.name}</h4>
                <div class="user-info">
                    <div>Email: ${user.email || 'Not provided'}</div>
                    <div>Registered: ${new Date(user.registrationDate).toLocaleDateString()}</div>
                    <div>ID: ${user.id}</div>
                </div>
                <div class="user-actions">
                    <button class="btn btn--sm btn--danger" onclick="app.deleteUser('${user.id}')">Delete</button>
                </div>
            `;
            usersList.appendChild(userCard);
        });

        showPage('admin-page');
    }

    // Delete user
    deleteUser(userId) {
        if (confirm('Are you sure you want to delete this user?')) {
            this.users = this.users.filter(user => user.id !== userId);
            this.saveUsers();
            this.showAdminPanel(); // Refresh the admin panel
        }
    }

    // Logout
    logout() {
        this.currentUser = null;
        sessionStorage.removeItem('currentUser');
        this.stopCamera();
        showPage('landing-page');
    }

    // Validate registration form
    validateRegistrationForm() {
        const name = document.getElementById('register-name').value.trim();
        const submitButton = document.getElementById('register-submit');
        
        if (name && this.faceDescriptor) {
            submitButton.disabled = false;
        } else {
            submitButton.disabled = true;
        }
    }

    // Show status message
    showStatus(elementId, message, type) {
        const element = document.getElementById(elementId);
        if (element) {
            element.textContent = message;
            element.className = `status-message ${type}`;
        }
    }

    // Local storage management
    loadUsers() {
        try {
            const stored = localStorage.getItem('faceAuthUsers');
            return stored ? JSON.parse(stored) : [];
        } catch (error) {
            console.error('Error loading users:', error);
            return [];
        }
    }

    saveUsers() {
        try {
            localStorage.setItem('faceAuthUsers', JSON.stringify(this.users));
        } catch (error) {
            console.error('Error saving users:', error);
        }
    }
}

// Page navigation
function showPage(pageId) {
    // Hide all pages
    document.querySelectorAll('.page').forEach(page => {
        page.classList.remove('active');
    });
    
    // Show target page
    const targetPage = document.getElementById(pageId);
    if (targetPage) {
        targetPage.classList.add('active');
    }
    
    // Stop camera when navigating away
    if (window.app && window.app.currentStream) {
        window.app.stopCamera();
    }
}

// Show admin panel
function showAdminPanel() {
    if (window.app) {
        window.app.showAdminPanel();
    }
}

// Logout function
function logout() {
    if (window.app) {
        window.app.logout();
    }
}

// Loading overlay functions
function showLoading() {
    const overlay = document.getElementById('loading-overlay');
    if (overlay) {
        overlay.classList.remove('hidden');
    }
}

function hideLoading() {
    const overlay = document.getElementById('loading-overlay');
    if (overlay) {
        overlay.classList.add('hidden');
    }
}

// Initialize app when DOM is loaded
document.addEventListener('DOMContentLoaded', () => {
    window.app = new FaceAuthApp();
    
    // Ensure loading overlay is hidden initially
    hideLoading();
});

// Handle page visibility changes
document.addEventListener('visibilitychange', () => {
    if (document.hidden && window.app) {
        window.app.stopCamera();
    }
});

// Handle window unload
window.addEventListener('beforeunload', () => {
    if (window.app) {
        window.app.stopCamera();
    }
});