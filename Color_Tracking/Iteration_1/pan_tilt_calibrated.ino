/*
  Calibrated Pan/Tilt controller for ANY OpenCV script.

  The Arduino owns the hardware calibration (home, invert, limits), so a
  script only has to speak in simple, standard terms:

    Standard (logical) angles:  90 = straight ahead (home).
    Pan : bigger number = same direction as a normal servo.
    Tilt: object BELOW the centre of the image -> tilt number goes UP.
    The sketch then maps these to your real servo angles using the
    PAN_HOME / TILT_HOME / invert flags below.

  Serial 115200 baud, one command per line (end with \n):

    O cx,cy,w,h     Object pixel position + frame size. Arduino tracks.
                    e.g.  "O 400,200,640,480"
    A pan,tilt      Go to standard angles.   e.g. "A 90,90"   (also plain "90,90")
    R pan,tilt      Go to RAW servo angles (for calibrating).  e.g. "R 90,140"
    C               Go to home
    G kpPan,kpTilt  Gains in thousandths of deg/pixel.  e.g. "G 30,30"
    D px            Deadzone in pixels.                 e.g. "D 15"
    I pan,tilt      Invert flags (0/1).                 e.g. "I 0,1"

  Object lost? Just stop sending "O" lines: the servos hold position.

  Wiring: Pan -> D9, Tilt -> D10, servos on external 5V, common GND.
  Put this in a sketch with ONE .ino file only.
*/

#include <Servo.h>

// ---------- Pins ----------
const uint8_t PAN_PIN  = 9;
const uint8_t TILT_PIN = 10;

// ---------- PHYSICAL servo calibration (your mount) ----------
const int PAN_MIN  = 10,  PAN_MAX  = 150, PAN_HOME  = 90;
const int TILT_MIN = 50,  TILT_MAX = 170, TILT_HOME = 140;

// Flip these if a servo moves the wrong way
bool invertPan  = false;
bool invertTilt = true;

// ---------- Tracking tuning (used by the "O" command) ----------
float kpPan  = 0.030;       // degrees per pixel of error
float kpTilt = 0.030;
int   deadzone = 15;        // pixels

// ---------- Smoothing ----------
const float MAX_STEP_DEG = 2.0;     // max movement per update
const unsigned long STEP_MS = 15;   // update interval

Servo panServo, tiltServo;

// Standard ("logical") angles. 90 = home.
float panTarget = 90, tiltTarget = 90;
float panCur    = 90, tiltCur    = 90;
float panLo, panHi, tiltLo, tiltHi;     // logical limits derived from physical ones

unsigned long lastStep = 0;
char buf[48];
uint8_t len = 0;

// logical <-> physical
float toPhys(float logical, int home, bool inv) {
  return home + (inv ? -1.0 : 1.0) * (logical - 90.0);
}
float toLogical(float phys, int home, bool inv) {
  return 90.0 + (inv ? -1.0 : 1.0) * (phys - home);
}

void updateLimits() {
  float a = toLogical(PAN_MIN, PAN_HOME, invertPan);
  float b = toLogical(PAN_MAX, PAN_HOME, invertPan);
  panLo = min(a, b);  panHi = max(a, b);
  a = toLogical(TILT_MIN, TILT_HOME, invertTilt);
  b = toLogical(TILT_MAX, TILT_HOME, invertTilt);
  tiltLo = min(a, b); tiltHi = max(a, b);
  panTarget  = constrain(panTarget,  panLo,  panHi);
  tiltTarget = constrain(tiltTarget, tiltLo, tiltHi);
}

// Parse up to maxN integers from a string, ignoring any separators.
int parseInts(const char *s, long *out, int maxN) {
  int n = 0;
  const char *p = s;
  while (*p && n < maxN) {
    char *end;
    long v = strtol(p, &end, 10);
    if (end == p) { p++; continue; }
    out[n++] = v;
    p = end;
  }
  return n;
}

void handleLine(char *line) {
  while (*line == ' ') line++;
  if (!*line) return;

  long v[4];
  char c = toupper(*line);

  if (c == 'C') {
    panTarget = 90;
    tiltTarget = 90;
  }
  else if (c == 'O') {
    if (parseInts(line + 1, v, 4) >= 4 && v[2] > 0 && v[3] > 0) {
      float errX = v[0] - v[2] / 2.0;     // + = object right of centre
      float errY = v[1] - v[3] / 2.0;     // + = object below centre
      if (fabs(errX) > deadzone) panTarget  -= kpPan  * errX;
      if (fabs(errY) > deadzone) tiltTarget += kpTilt * errY;
      panTarget  = constrain(panTarget,  panLo,  panHi);
      tiltTarget = constrain(tiltTarget, tiltLo, tiltHi);
    }
  }
  else if (c == 'A' || c == '-' || (c >= '0' && c <= '9')) {
    const char *start = (c == 'A') ? line + 1 : line;
    if (parseInts(start, v, 2) >= 2) {
      panTarget  = constrain((float)v[0], panLo,  panHi);
      tiltTarget = constrain((float)v[1], tiltLo, tiltHi);
    }
  }
  else if (c == 'R') {
    if (parseInts(line + 1, v, 2) >= 2) {
      panTarget  = constrain(toLogical(v[0], PAN_HOME,  invertPan),  panLo,  panHi);
      tiltTarget = constrain(toLogical(v[1], TILT_HOME, invertTilt), tiltLo, tiltHi);
    }
  }
  else if (c == 'G') {
    if (parseInts(line + 1, v, 2) >= 2) {
      kpPan  = v[0] / 1000.0;
      kpTilt = v[1] / 1000.0;
    }
  }
  else if (c == 'D') {
    if (parseInts(line + 1, v, 1) >= 1) deadzone = max(0L, v[0]);
  }
  else if (c == 'I') {
    if (parseInts(line + 1, v, 2) >= 2) {
      invertPan  = (v[0] != 0);
      invertTilt = (v[1] != 0);
      updateLimits();
    }
  }
}

void readSerial() {
  while (Serial.available() > 0) {
    char ch = (char)Serial.read();
    if (ch == '\n') {
      buf[len] = '\0';
      handleLine(buf);
      len = 0;
    } else if (ch != '\r') {
      if (len < sizeof(buf) - 1) buf[len++] = ch;
      else len = 0;                       // overflow: drop the line
    }
  }
}

float stepToward(float cur, float target) {
  float diff = target - cur;
  if (diff >  MAX_STEP_DEG) diff =  MAX_STEP_DEG;
  if (diff < -MAX_STEP_DEG) diff = -MAX_STEP_DEG;
  return cur + diff;
}

void setup() {
  Serial.begin(115200);
  updateLimits();
  panServo.attach(PAN_PIN);
  tiltServo.attach(TILT_PIN);
  panServo.write(PAN_HOME);       // start exactly at the physical home
  tiltServo.write(TILT_HOME);
}

void loop() {
  readSerial();

  unsigned long now = millis();
  if (now - lastStep >= STEP_MS) {
    lastStep = now;
    panCur  = stepToward(panCur,  panTarget);
    tiltCur = stepToward(tiltCur, tiltTarget);

    int panOut  = constrain((int)round(toPhys(panCur,  PAN_HOME,  invertPan)),  PAN_MIN,  PAN_MAX);
    int tiltOut = constrain((int)round(toPhys(tiltCur, TILT_HOME, invertTilt)), TILT_MIN, TILT_MAX);
    panServo.write(panOut);
    tiltServo.write(tiltOut);
  }
}
