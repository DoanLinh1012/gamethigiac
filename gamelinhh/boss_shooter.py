import cv2
import mediapipe as mp
import math
import numpy as np
import random
import time
import os
import pygame # Thêm thư viện âm thanh

# --- 1. KHỞI TẠO HỆ THỐNG & ÂM THANH ---
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)

WIDTH, HEIGHT = 1280, 720
cap = cv2.VideoCapture(0)
cap.set(3, WIDTH)
cap.set(4, HEIGHT)

# Khởi tạo Mixer Âm thanh
pygame.mixer.init()

# Hàm tải âm thanh an toàn (Không crash nếu thiếu file)
def load_sound(path, volume=0.5):
    if os.path.exists(path):
        sound = pygame.mixer.Sound(path)
        sound.set_volume(volume)
        return sound
    return None

snd_shoot = load_sound('assets/shoot.wav', 0.2)
snd_nuke = load_sound('assets/nuke.wav', 0.6)
if os.path.exists('assets/bgm.mp3'):
    pygame.mixer.music.load('assets/bgm.mp3')
    pygame.mixer.music.set_volume(0.3)
    pygame.mixer.music.play(-1) # Phát nhạc nền lặp lại liên tục

# --- 2. HÀM ĐỒ HỌA ---
def overlay_image_alpha(img, img_overlay, x, y):
    """Hàm chèn ảnh trong suốt an toàn"""
    y1, y2 = max(0, y), min(img.shape[0], y + img_overlay.shape[0])
    x1, x2 = max(0, x), min(img.shape[1], x + img_overlay.shape[1])
    y1o, y2o = max(0, -y), min(img_overlay.shape[0], img.shape[0] - y)
    x1o, x2o = max(0, -x), min(img_overlay.shape[1], img.shape[1] - x)
    if y1 >= y2 or x1 >= x2 or y1o >= y2o or x1o >= x2o: return img
    img_crop = img[y1:y2, x1:x2]
    img_overlay_crop = img_overlay[y1o:y2o, x1o:x2o]
    if len(img_overlay_crop.shape) == 3 and img_overlay_crop.shape[2] == 4:
        alpha = img_overlay_crop[:, :, 3] / 255.0
        alpha_inv = 1.0 - alpha
        for c in range(3):
            img_crop[:, :, c] = (alpha * img_overlay_crop[:, :, c] + alpha_inv * img_crop[:, :, c])
    else: img_crop[:, :, :3] = img_overlay_crop[:, :, :3]
    return img

def draw_neon_text(img, text, pos, font_scale, color, thickness=2, center=False):
    if center:
        text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, font_scale, thickness+3)[0]
        pos = (WIDTH//2 - text_size[0]//2, pos[1])
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_DUPLEX, font_scale, color, thickness+4)
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_DUPLEX, font_scale, (255,255,255), thickness)

# --- 3. DATA CÁC MÀN CHƠI (HÌNH ẢNH ĐỘC LẬP) ---
levels = [
    {"title": "LEVEL 1: TRAI DAT", "hp": 500, "speed": 8, "meteor": 0.00, "bg": "assets/bg1.jpg", "boss": "assets/boss1.png", "color": (0, 255, 0)},
    {"title": "LEVEL 2: SAO HOA", "hp": 1000, "speed": 10, "meteor": 0.02, "bg": "assets/bg2.jpg", "boss": "assets/boss2.png", "color": (0, 255, 255)},
    {"title": "LEVEL 3: THIEN THACH", "hp": 1800, "speed": 13, "meteor": 0.04, "bg": "assets/bg3.jpg", "boss": "assets/boss3.png", "color": (0, 165, 255)},
    {"title": "LEVEL 4: SAO MOC", "hp": 2500, "speed": 16, "meteor": 0.06, "bg": "assets/bg4.jpg", "boss": "assets/boss4.png", "color": (0, 0, 255)},
    {"title": "FINAL: CHICKEN GOD", "hp": 4000, "speed": 20, "meteor": 0.10, "bg": "assets/bg5.jpg", "boss": "assets/boss5.png", "color": (255, 0, 255)}
]

# Tải Tàu người chơi
img_ship = cv2.resize(cv2.imread('assets/ship.png', cv2.IMREAD_UNCHANGED), (80, 80)) if os.path.exists('assets/ship.png') else None

# --- 4. BIẾN GAME TRẠNG THÁI ---
game_state = "MENU" # MENU, PLAYING, LEVEL_UP, GAMEOVER, WIN
current_lvl = 0

player_hp, player_mp = 100, 100
player_x, player_y = WIDTH // 2, HEIGHT - 100
boss_health, max_boss_health, boss_speed = 0, 0, 0
boss_x, boss_y, boss_dir = WIDTH // 2, 120, 1

bg_img, img_boss = None, None
bullets, particles, falling_bots = [], [], []
invulnerable_frames = 0
last_fire_time = {1: 0, 4: 0}
transition_timer = 0

def setup_level(lvl_idx):
    global boss_health, max_boss_health, boss_speed, boss_x, bg_img, img_boss, bullets, falling_bots
    cfg = levels[lvl_idx]
    boss_health = max_boss_health = cfg["hp"]
    boss_speed = cfg["speed"]
    boss_x = WIDTH // 2
    bullets.clear()
    falling_bots.clear()
    
    # Tải Nền và Boss riêng cho ải này
    bg_img = cv2.resize(cv2.imread(cfg["bg"]), (WIDTH, HEIGHT)) if os.path.exists(cfg["bg"]) else np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    img_boss = cv2.resize(cv2.imread(cfg["boss"], cv2.IMREAD_UNCHANGED), (180, 180)) if os.path.exists(cfg["boss"]) else None

def count_fingers(hand_lms):
    tips = [8, 12, 16, 20]
    return sum([1 for tip in tips if hand_lms.landmark[tip].y < hand_lms.landmark[tip-2].y])

# --- 5. VÒNG LẶP CHÍNH ---
while cap.isOpened():
    success, frame = cap.read()
    if not success: break
    frame = cv2.flip(frame, 1)
    
    # Nếu chưa load màn chơi, dùng nền đen
    game_interface = bg_img.copy() if bg_img is not None else np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)

    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)
    current_time = time.time()
    current_skill = 0

    if results.multi_hand_landmarks:
        for hand_lms in results.multi_hand_landmarks:
            player_x = int(hand_lms.landmark[8].x * WIDTH)
            player_x = max(50, min(WIDTH - 50, player_x)) 
            current_skill = count_fingers(hand_lms)

    # ================= MENU CHỌN MÀN CHƠI =================
    if game_state == "MENU":
        draw_neon_text(game_interface, "SUPER CHICKEN SHOOTER", (0, 150), 2.5, (0, 255, 255), 4, center=True)
        draw_neon_text(game_interface, "CHON MAN CHOI BANG SO NGON TAY", (0, 250), 1.2, (255, 255, 255), 2, center=True)
        
        # Vẽ danh sách màn
        for i, lvl in enumerate(levels):
            y_pos = 350 + (i * 60)
            color = (0, 255, 0) if current_skill == i + 1 else (150, 150, 150)
            draw_neon_text(game_interface, f"[{i+1} NGON] {lvl['title']}", (WIDTH//2 - 200, y_pos), 1, color, 2)
        
        # Chọn màn khi giơ đúng số ngón tay
        if current_skill >= 1 and current_skill <= 5:
            draw_neon_text(game_interface, f"DANG TAI MAN {current_skill}...", (0, HEIGHT - 100), 1.5, (0, 0, 255), 3, center=True)
            if current_time - transition_timer > 2: # Giữ ngón tay 2 giây để chọn
                current_lvl = current_skill - 1
                player_hp, player_mp = 100, 100
                setup_level(current_lvl)
                game_state = "PLAYING"
        else:
            transition_timer = current_time # Reset timer nếu đổi số ngón tay

    # ================= LOGIC GAME =================
    elif game_state == "PLAYING":
        if player_hp > 0: player_mp = min(100, player_mp + 0.3)
        if invulnerable_frames > 0: invulnerable_frames -= 1

        cfg = levels[current_lvl]
        c_color = cfg["color"]

        # 1. Bắn đạn + Âm thanh
        if results.multi_hand_landmarks and player_hp > 0:
            if current_skill == 1 and current_time - last_fire_time[1] > 0.15:
                bullets.append([player_x, player_y, 1])
                last_fire_time[1] = current_time
                if snd_shoot: snd_shoot.play() # Phát tiếng súng
            
            elif current_skill == 0 and current_time - last_fire_time[4] > 1.0:
                if player_mp >= 50:
                    bullets.append([player_x, player_y, 4])
                    player_mp -= 50
                    last_fire_time[4] = current_time
                    if snd_nuke: snd_nuke.play() # Phát tiếng nuke

        # 2. Sinh Thiên thạch
        if random.random() < cfg["meteor"]:
            falling_bots.append([random.randint(50, WIDTH - 50), -50, random.randint(8, 18)])

        for bot in falling_bots[:]:
            bot[1] += bot[2]
            cv2.circle(game_interface, (bot[0], bot[1]), 20, (50, 50, 50), -1)
            cv2.circle(game_interface, (bot[0], bot[1]), 10, (100, 100, 100), -1)
            
            if invulnerable_frames == 0 and math.hypot(bot[0] - player_x, bot[1] - player_y) < 40:
                player_hp -= 15; invulnerable_frames = 30
                if bot in falling_bots: falling_bots.remove(bot)
                for _ in range(8): particles.append([player_x, player_y, random.randint(-10,10), random.randint(-10,10), 30, (0,0,255)])
            elif bot[1] > HEIGHT and bot in falling_bots: falling_bots.remove(bot)

        # 3. Boss Di Chuyển
        boss_x += boss_speed * boss_dir
        if boss_x <= 150 or boss_x >= WIDTH - 150: boss_dir *= -1

        # 4. Đạn trúng Boss
        for b in bullets[:]:
            b[1] -= 25 if b[2] == 1 else 35
            color = (0, 255, 0) if b[2] == 1 else (255, 0, 255)
            cv2.circle(game_interface, (b[0], b[1]), 10 if b[2] == 1 else 35, color, -1)
            
            if math.hypot(b[0] - boss_x, b[1] - boss_y) < 100:
                boss_health -= 5 if b[2] == 1 else 150
                if b in bullets: bullets.remove(b)
                for _ in range(5): particles.append([b[0], b[1], random.randint(-15,15), random.randint(-15,15), 20, color])
            elif b[1] < 0 and b in bullets: bullets.remove(b)

        # Vẽ Particles
        for p in particles[:]:
            p[0] += p[2]; p[1] += p[3]; p[4] -= 2
            cv2.circle(game_interface, (p[0], p[1]), max(1, p[4]), p[5], -1)
            if p[4] <= 0: particles.remove(p)

        # 5. Vẽ Nhân vật & Boss
        if img_boss is not None: overlay_image_alpha(game_interface, img_boss, boss_x - img_boss.shape[1]//2, boss_y - img_boss.shape[0]//2)
        else: cv2.circle(game_interface, (boss_x, boss_y), 80, c_color, -1)

        if invulnerable_frames == 0 or invulnerable_frames % 4 < 2:
            if img_ship is not None: overlay_image_alpha(game_interface, img_ship, player_x - img_ship.shape[1]//2, player_y - img_ship.shape[0]//2)
            else:
                pts = np.array([[player_x, player_y-40], [player_x-30, player_y+30], [player_x+30, player_y+30]], np.int32)
                cv2.fillPoly(game_interface, [pts], (255, 255, 0))
            if invulnerable_frames > 0: cv2.circle(game_interface, (player_x, player_y), 60, (0, 255, 255), 3)

        # 6. UI Màn Hình
        draw_neon_text(game_interface, f"{cfg['title']} - HP: {int(max(0,boss_health))}", (0, 40), 1, c_color, center=True)
        cv2.rectangle(game_interface, (WIDTH//2 - 300, 50), (WIDTH//2 + 300, 60), c_color, 2)
        cv2.rectangle(game_interface, (WIDTH//2 - 300, 50), (WIDTH//2 - 300 + int(600 * (max(0, boss_health)/max_boss_health)), 60), c_color, -1)

        draw_neon_text(game_interface, f"HP: {int(max(0, player_hp))}", (20, HEIGHT - 85), 1, (0, 255, 0))
        cv2.rectangle(game_interface, (20, HEIGHT - 80), (320, HEIGHT - 65), (0, 255, 0), 2)
        cv2.rectangle(game_interface, (20, HEIGHT - 80), (20 + int(300 * max(0, player_hp)/100), HEIGHT - 65), (0, 255, 0), -1)
        
        draw_neon_text(game_interface, f"MP: {int(player_mp)}", (20, HEIGHT - 35), 1, (255, 100, 0))
        cv2.rectangle(game_interface, (20, HEIGHT - 30), (320, HEIGHT - 15), (255, 100, 0), 2)
        cv2.rectangle(game_interface, (20, HEIGHT - 30), (20 + int(300 * player_mp/100), HEIGHT - 15), (255, 100, 0), -1)

        # Kiểm tra Thắng/Thua
        if player_hp <= 0: game_state = "GAMEOVER"
        elif boss_health <= 0:
            if current_lvl < len(levels) - 1:
                game_state = "LEVEL_UP"
                transition_timer = current_time
            else: game_state = "WIN"

    # ================= MÀN HÌNH CHUYỂN TIẾP =================
    elif game_state == "LEVEL_UP":
        draw_neon_text(game_interface, "TIEU DIET BOSS THANH CONG!", (0, HEIGHT//2 - 40), 2, (0, 255, 255), 4, center=True)
        draw_neon_text(game_interface, "CHUAN BI SANG MAN TIEP THEO...", (0, HEIGHT//2 + 20), 1, (0, 255, 0), 2, center=True)
        if current_time - transition_timer > 3:
            current_lvl += 1
            setup_level(current_lvl)
            player_hp = min(100, player_hp + 50)
            player_mp = 100
            game_state = "PLAYING"

    elif game_state in ["GAMEOVER", "WIN"]:
        txt = "GAME OVER" if game_state == "GAMEOVER" else "VICTORY! BAN DA PHA DAO!"
        clr = (0, 0, 255) if game_state == "GAMEOVER" else (0, 255, 0)
        draw_neon_text(game_interface, txt, (0, HEIGHT//2 - 50), 3, clr, 5, center=True)
        draw_neon_text(game_interface, "GIO 5 NGON TAY DE QUAY LAI MENU", (0, HEIGHT//2 + 50), 1, (255, 255, 255), 2, center=True)
        if current_skill == 5: game_state = "MENU"

    # --- CAMERA GÓC (PiP) ---
    frame_pip = cv2.resize(frame, (240, 160))
    cv2.rectangle(frame_pip, (0, 0), (240, 160), (0, 255, 255), 3)
    pip_h, pip_w = frame_pip.shape[:2]
    game_interface[HEIGHT - pip_h - 10 : HEIGHT - 10, WIDTH - pip_w - 10 : WIDTH - 10] = frame_pip

    cv2.imshow("Super Chicken Shooter: Ultimate Edition", game_interface)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
pygame.mixer.quit()
cv2.destroyAllWindows()