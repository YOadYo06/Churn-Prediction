// k6 run load/predict.js          Change the load with:  k6 run -e RATE=50 load/predict.js
import http from "k6/http";
import { check } from "k6";

export const options = {
  scenarios: {
    steady: {
      executor: "constant-arrival-rate", // a fixed rate, even if the server slows down
      rate: Number(__ENV.RATE || 20),
      timeUnit: "1s",
      duration: __ENV.DURATION || "30s",
      preAllocatedVUs: 50,
      maxVUs: 200,
    },
  },
  thresholds: {
    http_req_duration: ["p(95)<200"], // the requirement
    http_req_failed: ["rate<0.01"],
  },
};

const url = (__ENV.URL || "http://localhost:8000") + "/v1/predictions";
const headers = { "Content-Type": "application/json", "X-API-Key": __ENV.API_KEY || "dev-key" };

export default function () {
  const tenure = Math.floor(Math.random() * 72);
  const body = {
    customer_id: `load-${__VU}-${__ITER}`,
    features: {
      gender: "Female", senior_citizen: 0, partner: "No", dependents: "No", tenure: tenure,
      phone_service: "Yes", multiple_lines: "No", internet_service: "Fiber optic", online_security: "No",
      online_backup: "No", device_protection: "No", tech_support: "No", streaming_tv: "No",
      streaming_movies: "No", contract: "Month-to-month", paperless_billing: "Yes",
      payment_method: "Electronic check", monthly_charges: 70.5, total_charges: 70.5 * tenure,
    },
  };
  const response = http.post(url, JSON.stringify(body), { headers });
  check(response, { "status is 200": (r) => r.status === 200 });
}