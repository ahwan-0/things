package com.jpmc.midascore.component;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.stereotype.Component;
import org.springframework.web.client.RestTemplate;
import org.springframework.http.*;
import java.util.Map;
import java.util.HashMap;

@Component
public class FraudClient {

    private static final Logger log = LoggerFactory.getLogger(FraudClient.class);
    private static final String FRAUD_API = "http://localhost:8090/predict";

    private final RestTemplate restTemplate = new RestTemplate();

    public double getFraudScore(double amount, int hourOfDay, double amountZscore, double avgAmount7d, int txVelocity) {
        try {
            Map<String, Object> body = new HashMap<>();
            body.put("amount",          amount);
            body.put("hour_of_day",     hourOfDay);
            body.put("is_odd_hour",     (hourOfDay >= 2 && hourOfDay <= 4) ? 1 : 0);
            body.put("is_round_number", (amount % 100 < 1) ? 1 : 0);
            body.put("is_large_amount", (amount > 450) ? 1 : 0);
            body.put("amount_zscore",   amountZscore);
            body.put("avg_amount_7d",   avgAmount7d);
            body.put("tx_velocity",     txVelocity);
            body.put("is_high_velocity",(txVelocity > 4) ? 1 : 0);

            HttpHeaders headers = new HttpHeaders();
            headers.setContentType(MediaType.APPLICATION_JSON);
            HttpEntity<Map<String, Object>> request = new HttpEntity<>(body, headers);

            ResponseEntity<Map> response = restTemplate.postForEntity(FRAUD_API, request, Map.class);
            Map<String, Object> result = response.getBody();

            double score = ((Number) result.get("xgb_fraud_score")).doubleValue();
            String verdict = (String) result.get("verdict");
            log.info("Fraud check: score={} verdict={}", score, verdict);
            return score;

        } catch (Exception e) {
            log.warn("Fraud API unavailable, defaulting to score 0.0: {}", e.getMessage());
            return 0.0;
        }
    }
}
