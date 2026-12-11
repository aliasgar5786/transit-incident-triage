# Error analysis: `qwen2.5-0.5b_lora` on `test`

64 category errors out of 580 reports.

## Most frequent confusions (gold → predicted)

### rail_collision → other  (8)

- *Rail Collision*: The Train operator operating the 2145 ‘ c ’ euc/ reported activating the train emergency brakes upon observing an individual on the roadbed while entering [REDACTED] . The train was unable to stop prior to striking the customer . EMS responded and transported ...

- *Rail Collision*: The Train operator operating the 2257 'd ' bpk / stl reported the train emergency brakes were activated leaving [REDACTED] . Upon investigation an individual was found under Car [REDACTED] . As per nypd the individual fell between car from the platform as the ...

### other → fire  (5)

- *Other*: a fire alarm activation occurred at [REDACTED] . Seven employees evacuated the facility . FDNY responded , and the cause was unfounded . No injuries were reported , and employees were subsequently permitted to RE - enter the facility at 0156 hours .

- *Other*: University District Station Platform : Fire alarm activation due to a mechanical issue with the fire sprinkler system . Station evacuated due to alarm . Investigation determined a busted seal caused a leak in the system and activated alarm . a fire watch was i...

### robbery_theft → assault_on_public  (4)

- *Robbery*: Suspects punched and kicked a rider . victim was stabbed by an unknown suspect . victim was transported to [REDACTED] for laceration to his right thigh and fractured nose .

- *Robbery*: Suspect and a person waiting for a train engaged in mutual combat after suspect pulled victim 's chain off his neck . victim was transported to [REDACTED] for a laceration to the back of the head .

### rail_collision → derailment  (4)

- *Rail Collision*: On Friday , July 3 , 2026 , Vehicle [REDACTED] [REDACTED] approached the intersection at [REDACTED] while following a proceed signal . Meanwhile , Vehicle [REDACTED] , Houston Fire Department [REDACTED] , was traveling west on [REDACTED] . [REDACTED] Houston F...

- *Rail Collision*: acid [REDACTED]- The train was traveling west on [REDACTED] , proceeding through the intersection at [REDACTED] on a permissive signal . a car [REDACTED] traveling north on 10th Ave , collided with the side of the train 's trailing car . The collision caused t...

### assault_on_worker → other  (3)

- *Non-Physical Assault on an Operator*: assault [REDACTED] [REDACTED] Worker / Non - Physical - At 12:37 pm , an unruly female on Bus [REDACTED] was breaking objects on the bus including striking the glass door of bus causing it to spiderweb and break . operator reported the event as a employee assa...

- *Physical Assault on an Operator*: 10:43 pm . Bus was parked at the transit center on layover . Someone from across the street pointed a laser through the window / windshield into the bus operators eye . operator experienced vision difficulty in one eye and was transported from the scene .

### assault_on_worker → security_threat  (3)

- *Physical Assault on an Operator*: On February 5 , 2026 , Bus [REDACTED] was stationary at 95th and [REDACTED] when a passenger sprayed an unknown substance at the operator . As a result [REDACTED] [REDACTED] incident , the operator was transported to a medical facility for evaluation .

- *Physical Assault on Other Transit Worker*: sin-[REDACTED] and STARS The OCC reported that an unknown customer threw unknown liquid at conductor [REDACTED] on the southbound platform . NYPD and Emergency Medical Service [REDACTED] responded . CO was removed to Lenox Hills Hospital .


## Disagreements with `tfidf_logreg`

- Fine-tuned LLM right, tfidf_logreg wrong: **49**
- tfidf_logreg right, fine-tuned LLM wrong: **36**

### Examples the LLM gets right and tfidf_logreg misses

- gold `rail_collision`, tfidf_logreg said `non_rail_collision`: acid [REDACTED] , [REDACTED]- The train was traveling north on NW 6th Ave , negotiating a curve east onto [REDACTED] St. a bus was stopped close to the dynamic envelope on NW 6th Ave in the left adjacent lane . As the tr...

- gold `assault_on_public`, tfidf_logreg said `assault_on_worker`: sin-[REDACTED] and STARS a MB/12 , victim , was in a verbal dispute with a FB/42 , perpetrator , his mother , aboard a northbound 1 train . The perpetrator , who was intoxicated , physically restrained the victim against...

- gold `self_harm`, tfidf_logreg said `non_rail_collision`: Bus [REDACTED] was deadheading southbound on [REDACTED] approaching the University Blvd . East exit . a male pedestrian was standing in the center of the right - hand travel lane with his arms outstretched to the sides ....

- gold `assault_on_public`, tfidf_logreg said `assault_on_worker`: At [REDACTED] bus stop , Bus operator called stating that a passenger assaulted another passenger on the bus and then took off . operator was asked if the person that was assaulted wanted medical or Police . operator sta...

- gold `non_rail_collision`, tfidf_logreg said `self_harm`: PED ran into street in front of coach and was struck . PED was transported .

### Examples tfidf_logreg gets right and the LLM misses

- gold `assault_on_worker`, LLM said `other`: assault [REDACTED] [REDACTED] Worker / Non - Physical - At 12:37 pm , an unruly female on Bus [REDACTED] was breaking objects on the bus including striking the glass door of bus causing it to spiderweb and break . operat...

- gold `assault_on_worker`, LLM said `security_threat`: On February 5 , 2026 , Bus [REDACTED] was stationary at 95th and [REDACTED] when a passenger sprayed an unknown substance at the operator . As a result [REDACTED] [REDACTED] incident , the operator was transported to a m...

- gold `assault_on_worker`, LLM said `security_threat`: sin-[REDACTED] and STARS The OCC reported that an unknown customer threw unknown liquid at conductor [REDACTED] on the southbound platform . NYPD and Emergency Medical Service [REDACTED] responded . CO was removed to Len...

- gold `other`, LLM said `derailment`: operator was operating LRV into the Convention Center NB . After servicing the station , the operator got his T - Signal and proceeded to move forward . While he tried to move forward , he stated that his train did not m...

- gold `self_harm`, LLM said `rail_collision`: Individual laying between running rails and the platform was struck by the train at [REDACTED] . Individual was removed alive by emergency service personnel and transported to the hospital .
