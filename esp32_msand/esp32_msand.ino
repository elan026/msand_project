/* esp32_msand.ino
   Reads DHT22, Capacitive moisture via ADC, HX711 load cell
   Sends JSON to Flask server via HTTP POST every INTERVAL seconds.
*/

#include <WiFi.h>
#include <HTTPClient.h>
#include "HX711.h"
#include "DHT.h"

// ---- WiFi & Server ----
const char* ssid     = "elan";
const char* password = "12345678";
const char* serverUrl = "http://192.168.56.1:5000/api/sensor-data";
 // <-- Change this to your Flask server IP

// ---- Pin Definitions ----
#define DHTPIN 4
#define DHTTYPE DHT22
#define LOADCELL_DOUT_PIN 32
#define LOADCELL_SCK_PIN 33
#define MOISTURE_PIN 34

// ---- Timing ----
const unsigned long SEND_INTERVAL_MS = 15000;

// ---- Global Objects ----
DHT dht(DHTPIN, DHTTYPE);
HX711 scale;

// ---- Calibration Values ----
float loadcell_offset = 0.0;
float loadcell_scale = 2280.0; // Adjust after calibration
int moisture_adc_dry = 3000;
int moisture_adc_wet = 1000;

unsigned long lastSend = 0;

// ---- Function Prototypes ----
long readRawAverage(int times = 10);
float readWeightGrams();
int readMoistureADC();
float mapMoisturePercent(int adc);
void sendReadings();

void setup() {
  Serial.begin(115200);
  Serial.println("\nBooting M-Sand IoT Node...");

  WiFi.begin(ssid, password);
  Serial.print("Connecting to WiFi");
  int cnt = 0;
  while (WiFi.status() != WL_CONNECTED && cnt < 30) {
    Serial.print(".");
    delay(500);
    cnt++;
  }

  if (WiFi.status() == WL_CONNECTED)
    Serial.println("\n✅ WiFi Connected!");
  else
    Serial.println("\n⚠️ WiFi Not Connected.");

  dht.begin();
  scale.begin(LOADCELL_DOUT_PIN, LOADCELL_SCK_PIN);
  Serial.println("HX711 initialized.");

  long zero = readRawAverage(10);
  loadcell_offset = zero;
  Serial.print("Scale raw offset: ");
  Serial.println(zero);
}

void loop() {
  if (millis() - lastSend >= SEND_INTERVAL_MS) {
    lastSend = millis();
    sendReadings();
  }
  delay(10);
}

// ---- Helper Functions ----

long readRawAverage(int times) {
  long sum = 0;
  for (int i = 0; i < times; ++i) {
    while (!scale.is_ready()) delay(1);
    sum += scale.read();
  }
  return sum / times;
}

float readWeightGrams() {
  long raw = readRawAverage(10);
  float grams = (raw - loadcell_offset) / loadcell_scale;
  if (grams < 0) grams = 0;
  return grams;
}

int readMoistureADC() {
  return analogRead(MOISTURE_PIN);
}

float mapMoisturePercent(int adc) {
  if (adc >= moisture_adc_dry) return 0.0;
  if (adc <= moisture_adc_wet) return 100.0;
  float pct = (float)(moisture_adc_dry - adc) / (float)(moisture_adc_dry - moisture_adc_wet) * 100.0;
  return pct;
}

void sendReadings() {
  float temperature = dht.readTemperature();
  float humidity = dht.readHumidity();
  float weight_g = readWeightGrams();
  int adc_moist = readMoistureADC();
  float moisture_pct = mapMoisturePercent(adc_moist);

  if (isnan(temperature) || isnan(humidity)) {
    Serial.println("⚠️ Failed to read from DHT sensor!");
    return;
  }

  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("⚠️ WiFi Disconnected. Skipping send.");
    return;
  }

  String payload = "{";
  payload += "\"device_id\":\"ESP32_01\",";
  payload += "\"timestamp\":" + String((unsigned long)(millis() / 1000)) + ",";
  payload += "\"temperature\":" + String(temperature, 2) + ",";
  payload += "\"humidity\":" + String(humidity, 2) + ",";
  payload += "\"weight_g\":" + String(weight_g, 3) + ",";
  payload += "\"moisture_adc\":" + String(adc_moist) + ",";
  payload += "\"moisture_pct\":" + String(moisture_pct, 2);
  payload += "}";

  Serial.print("📤 Sending JSON: ");
  Serial.println(payload);

  HTTPClient http;
  http.begin(serverUrl);
  http.addHeader("Content-Type", "application/json");
  int httpResponseCode = http.POST(payload);

  if (httpResponseCode > 0) {
    String resp = http.getString();
    Serial.print("✅ Server Response: ");
    Serial.println(resp);
  } else {
    Serial.print("❌ Error on sending POST: ");
    Serial.println(httpResponseCode);
  }

  http.end();
}
