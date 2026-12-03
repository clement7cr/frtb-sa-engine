# Méthodologie détaillée

Ce document dérive **chaque formule du projet, pas à pas, avec des exemples chiffrés**. Les chiffres viennent du fichier `examples/sample_sensitivities.csv` et du run par défaut (`frtb-sa run --seed 7`).

**Sommaire**

0. [Le problème](#0-le-problème)
1. [Le SBM pas à pas : delta et vega](#1-le-sbm-pas-à-pas--delta-et-vega)
2. [La curvature](#2-la-curvature)
3. [Les sensibilités par AAD](#3-les-sensibilités-par-aad)
4. [Homogénéité et allocation d'Euler](#4-homogénéité-et-allocation-deuler)
5. [Expliquer une variation : gradients intégrés](#5-expliquer-une-variation--gradients-intégrés)
6. [La discontinuité de la formule réglementaire](#6-la-discontinuité-de-la-formule-réglementaire)
7. [La couverture optimale en capital](#7-la-couverture-optimale-en-capital)
8. [La validation](#8-la-validation)
9. [Questions d'entretien probables](#9-questions-dentretien-probables)

---

## 0. Le problème

L'approche standard FRTB (SA) se compose de trois blocs : le **SBM** (sensitivities-based method), le **DRC** (risque de défaut) et le **RRAO** (risques résiduels). Ce projet traite le SBM, qui concentre l'essentiel du travail quotidien d'une équipe market risk.

**L'idée centrale en une phrase :** si l'on écrit la formule réglementaire dans un outil de différentiation automatique (JAX), on obtient gratuitement le gradient du capital par rapport à chaque sensibilité. Trois outils en découlent :
- l'**allocation** du capital par trade (Euler) ;
- l'**explication** de chaque variation quotidienne (gradients intégrés) ;
- la **réduction** du capital par descente de gradient.

---

## 1. Le SBM pas à pas : delta et vega

### 1.1 Les quatre étapes

**Étape 1, la sensibilité pondérée.** Pour chaque facteur de risque $k$ :

$$
WS_k = RW_k \times s_k
$$

**Étape 2, l'agrégation dans un bucket** $b$ (une devise pour GIRR, un bucket de 1 à 13 pour les actions) :

$$
K_b = \sqrt{\max\Big(0,\ \sum_k WS_k^2 + \sum_{k\ne l}\rho_{kl}\,WS_k\,WS_l\Big)}, \qquad S_b = \sum_k WS_k
$$

**Étape 3, l'agrégation entre buckets :**

$$
\text{charge} = \sqrt{\sum_b K_b^2 + \sum_{b\ne c}\gamma_{bc}\,S_b\,S_c}
$$

Si la quantité sous la racine est négative, on remplace $S_b$ par $\max(\min(S_b, K_b), -K_b)$ (la « spécification alternative »).

**Étape 4, les trois scénarios de corrélation et le maximum :**

| Scénario | Corrélation utilisée |
|---|---|
| moyen | $\rho$ |
| haut | $\min(1{,}25\,\rho,\ 1)$ |
| bas | $\max(2\rho - 1,\ 0{,}75\,\rho)$ |

Pour chaque scénario, on additionne toutes les charges (delta, vega et curvature de toutes les classes de risque). **Le capital est le plus grand des trois totaux.**

### 1.2 Exemple chiffré : delta actions (scénario moyen)

Trois positions :
- **SX5E**, bucket 12 (indices de grandes capitalisations de pays avancés), $s = 3{,}5$ M€, $RW = 15\,\%$ ;
- **BANK_A**, bucket 8 (financières, grande capitalisation, pays avancé), $s = 2{,}0$ M€, $RW = 50\,\%$ ;
- **BANK_B**, bucket 8, $s = -1{,}2$ M€, $RW = 50\,\%$.

**Étape 1, les sensibilités pondérées :** $WS_{\text{SX5E}} = 525\,000$, $WS_A = 1\,000\,000$ et $WS_B = -600\,000$.

**Étape 2, le bucket 8.** La corrélation entre deux émetteurs différents du bucket 8 vaut 25 % :

$$
K_8 = \sqrt{1{,}0^2 + 0{,}6^2 + 2 \times 0{,}25 \times 1{,}0 \times (-0{,}6)}\ \text{M} = \sqrt{1{,}06}\ \text{M} = 1\,029\,563, \qquad S_8 = 400\,000
$$

Le bucket 12 ne contient qu'un facteur : $K_{12} = S_{12} = 525\,000$.

**Étape 3, entre buckets.** La corrélation $\gamma$ entre les buckets 8 et 12 vaut 45 % :

$$
\text{charge} = \sqrt{1{,}06 \times 10^{12} + 0{,}2756 \times 10^{12} + 2 \times 0{,}45 \times 400\,000 \times 525\,000} = \sqrt{1{,}5246 \times 10^{12}} = \mathbf{1\,234\,757}\ \text{€}
$$

C'est exactement la valeur du test `test_equity_delta_by_hand` et de la sortie de `frtb-sa capital`.

### 1.3 Exemple chiffré : GIRR delta, et pourquoi le scénario bas l'emporte

Les sensibilités EUR : 0,5 an : −0,9 M€ ; 5 ans : +20 M€ ; 10 ans : +430 M€ (par unité de taux). En USD : 5 ans : −180 M€.

**Les pondérations.** L'EUR et l'USD sont des devises « spécifiées », donc la banque peut diviser les pondérations par √2 : 1,1 % devient 0,778 % et 1,7 % devient 1,202 %. On obtient $WS_{10} = 0{,}00778 \times 430$ M $= 3\,344\,615$.

**Les corrélations entre ténors :** $\rho = \max(e^{-3\% \times |T_k - T_l|/\min(T_k,T_l)},\ 40\,\%)$, ce qui donne $\rho(5, 10) = e^{-0{,}03} = 0{,}970$ et $\rho(0{,}5, 10) = e^{-0{,}57} = 0{,}566$.

**Le résultat :** $K_{\text{EUR}} \approx 3{,}49$ M et $WS_{\text{USD}} = -1{,}40$ M. Entre devises, $\gamma = 50\,\%$.

| Scénario | $\gamma$ | Charge GIRR delta |
|---|---|---|
| bas | 37,5 % | 3 233 175 |
| moyen | 50 % | 3 041 704 |
| haut | 62,5 % | 2 837 341 |

**Pourquoi le scénario bas donne la charge la plus élevée :** le book est long en taux EUR et court en taux USD, donc $S_{\text{EUR}} \times S_{\text{USD}} < 0$. Plus la corrélation est forte, plus cette compensation réduit la charge. Le scénario bas retire une partie de la compensation. **En une phrase : pour un book couvert, c'est le scénario de corrélation basse qui mord.**

### 1.4 La vega

- **Sensibilité :** $s_k = \frac{\partial V}{\partial \sigma_k} \times \sigma_{\text{implicite}}$. Ce n'est pas la vega brute, mais la vega multipliée par la vol implicite de l'option.
- **Pondération :** $RW = \min\big(55\,\% \times \sqrt{LH/10},\ 100\,\%\big)$, où $LH$ est l'horizon de liquidité. Pour les actions de grande capitalisation, $LH = 20$ jours, ce qui donne 77,78 %. Pour GIRR, $LH = 60$ jours, donc 100 %.
- **Facteurs de risque :** les maturités d'option 0,5, 1, 3, 5 et 10 ans, et pour GIRR aussi la maturité résiduelle du sous-jacent.
- **Corrélations :** pour les actions, $\rho = \min(\rho^{\text{delta}}_{kl} \times e^{-1\% \times |T_k - T_l| / \min(T_k, T_l)},\ 1)$ ; pour GIRR, le produit du même terme exponentiel appliqué aux maturités d'option et aux maturités de sous-jacent.

**Exemple :** une option de maturité 2 ans tombe entre les vertex 1 an et 3 ans. Avec une interpolation linéaire de la vol, $\sigma(2) = \frac12\sigma_1 + \frac12\sigma_3$, sa vega se répartit donc pour moitié sur chacun des deux vertex. Le test `test_vega_is_vega_times_implied_vol_and_maps_to_two_vertices` vérifie que la somme retombe sur vega × vol.

---

## 2. La curvature

### 2.1 L'intuition

Le delta mesure une perte **linéaire**. La curvature mesure la perte **supplémentaire**, non linéaire, si le marché fait un grand mouvement : ±15 % pour un indice, ±50 % pour une banque, ±1,7 % en parallèle pour une courbe de taux.

$$
CVR_k^{\pm} = -\Big(V(x_k \pm RW_k) - V(x_k) \mp RW_k \times s_k\Big)
$$

### 2.2 Exemple chiffré

Prenons 1 000 puts SX5E vendus, à la monnaie, maturité 6 mois, et un choc de −15 %. La perte en réévaluation complète dépasse la perte prédite par le delta : c'est le gamma négatif du vendeur d'options. $CVR^-$ est positif, de l'ordre de 2,1 M€.

**Pour un acheteur d'options**, c'est l'inverse : le CVR est négatif, car la convexité joue en sa faveur, et la charge correspondante est nulle.

### 2.3 L'agrégation

$$
K_b^{\pm} = \sqrt{\max\Big(0,\ \sum_k \max(CVR_k^{\pm}, 0)^2 + \sum_{k\ne l}\rho_{kl}\,CVR_k^{\pm}\,CVR_l^{\pm}\,\psi(CVR_k^{\pm}, CVR_l^{\pm})\Big)}
$$

- $\psi(x, y) = 0$ si $x < 0$ et $y < 0$, et 1 sinon. **Deux gains de convexité ne se compensent pas entre eux.**
- On garde $K_b = \max(K_b^+, K_b^-)$, et $S_b$ = la somme des CVR **du côté retenu**. En cas d'égalité, on prend le côté haut si $\sum CVR^+ > \sum CVR^-$, sinon le côté bas.
- **Les corrélations de curvature sont les carrés des corrélations delta.** Pour deux banques du bucket 8 : $0{,}25^2 = 0{,}0625$.

**Une astuce d'implémentation :** le terme diagonal de la matrice $\rho\,CVR\,CVR^\top\,\psi$ vaut automatiquement $\max(CVR, 0)^2$. En effet, si $CVR_k < 0$, alors $\psi(CVR_k, CVR_k) = 0$. Une seule multiplication matricielle suffit donc.

---

## 3. Les sensibilités par AAD

### 3.1 Le principe

Le marché est stocké **exactement sur les vertex réglementaires** : les 10 ténors GIRR et les maturités vega. Le gradient du prix par rapport au marché **est donc** la sensibilité réglementaire. L'interpolation linéaire répartit automatiquement chaque sensibilité entre les deux vertex voisins, ce qui est exactement le mapping demandé par MAR21.

### 3.2 Pourquoi l'AAD (différentiation automatique adjointe)

| Méthode | Coût pour $n$ facteurs |
|---|---|
| bump-and-reprice | $n + 1$ réévaluations (ou $2n$ en différences centrées) |
| AAD (mode reverse) | environ 3 à 5 réévaluations, **quel que soit $n$** |

Un swap EUR dépend de 10 ténors et une option sur action de 10 ténors, 1 spot et 5 vertex de vol. Avec l'AAD, une seule passe arrière donne tout. **C'est ce qu'utilisent les grandes banques pour la XVA**, où $n$ se compte en milliers.

### 3.3 La différence avec la définition réglementaire

MAR21 définit le delta action comme $\frac{V(1{,}01\,S) - V(S)}{0{,}01}$, une différence finie avant. L'AAD donne la limite exacte $S\,\frac{\partial V}{\partial S}$. L'écart est un terme de gamma :

$$
\frac{V(1{,}01S) - V(S)}{0{,}01} = S\,V'(S) + \frac{0{,}01\,S^2}{2}V''(S) + O(0{,}01^2)
$$

Le test `test_equity_delta_matches_mar21_definition` vérifie l'accord à 0,1 % près avec la différence centrée, et à 5 % près avec la différence avant (l'écart restant est ce terme de gamma).

---

## 4. Homogénéité et allocation d'Euler

### 4.1 Le capital est homogène de degré 1

**Énoncé :** pour tout $\lambda > 0$, $C(\lambda x) = \lambda\,C(x)$. Si l'on double toutes les positions, le capital double.

**Preuve, brique par brique :**
1. $WS = RW \times s$ est linéaire, donc homogène de degré 1.
2. $K_b(\lambda\,WS) = \sqrt{\lambda^2 \times (\dots)} = \lambda\,K_b$.
3. La spécification alternative $\max(\min(\lambda S, \lambda K), -\lambda K) = \lambda \max(\min(S, K), -K)$.
4. $\psi$ ne dépend que des signes, inchangés pour $\lambda > 0$. Le choix du côté de la curvature et le choix du scénario (un max) sont aussi invariants.
5. Une somme et un max de fonctions homogènes de degré 1 restent homogènes de degré 1.

### 4.2 Le théorème d'Euler

On dérive $C(\lambda x) = \lambda C(x)$ par rapport à $\lambda$, puis on pose $\lambda = 1$ :

$$
\frac{d}{d\lambda}C(\lambda x)\Big|_{\lambda=1} = \sum_j x_j\,\frac{\partial C}{\partial x_j}(x) = C(x)
$$

**Vérification sur un exemple à deux facteurs**, avec $C = \sqrt{a^2 + b^2 + 2\rho ab}$ :

$$
a\,\frac{\partial C}{\partial a} + b\,\frac{\partial C}{\partial b} = \frac{a(a + \rho b) + b(b + \rho a)}{C} = \frac{a^2 + b^2 + 2\rho ab}{C} = C \quad\checkmark
$$

### 4.3 Par trade

Les sensibilités d'un trade sont linéaires en sa quantité, donc $x = \sum_i X_i$ où $X_i$ est le vecteur de sensibilités du trade $i$. On obtient :

$$
C = \sum_i X_i \cdot \nabla C(x)
$$

La contribution du trade $i$ est son vecteur de sensibilités multiplié par le **capital marginal** de chaque facteur.

### 4.4 Pourquoi pas le capital « standalone »

Si l'on calcule le capital de chaque trade isolément, la somme dépasse le total (c'est l'effet de diversification), et **une couverture reçoit une charge positive** alors qu'elle réduit le risque. Avec Euler, le swap de couverture DV01 EUR du run reçoit **−19,2 M€** : il libère du capital. La vente de puts au client reçoit +24,9 M€, environ 26 % du capital du desk.

---

## 5. Expliquer une variation : gradients intégrés

### 5.1 La dérivation

On pose $\gamma(\alpha) = a + \alpha(b - a)$ pour $\alpha \in [0, 1]$. Par le théorème fondamental de l'analyse :

$$
C(b) - C(a) = \int_0^1 \frac{d}{d\alpha}C(\gamma(\alpha))\,d\alpha = \sum_j (b_j - a_j)\underbrace{\int_0^1 \frac{\partial C}{\partial x_j}(\gamma(\alpha))\,d\alpha}_{\text{gradient moyen sur le chemin}}
$$

Chaque facteur $j$ reçoit **sa variation multipliée par son capital marginal moyen le long du chemin**. C'est l'allocation d'Aumann-Shapley ; en machine learning, on l'appelle *integrated gradients*. L'intégrale est calculée par la méthode du point milieu sur 1 024 points, avec un seul appel vectorisé à `jax.vmap(jax.grad)`.

### 5.2 Position contre marché

On découpe d'abord la journée en deux chemins :

$$
\underbrace{C(\text{book}_t, \text{marché}_{t-1}) - C(\text{book}_{t-1}, \text{marché}_{t-1})}_{\text{effet position}} + \underbrace{C(\text{book}_t, \text{marché}_t) - C(\text{book}_t, \text{marché}_{t-1})}_{\text{effet marché}}
$$

Sur le premier chemin, seuls les trades nouveaux ou clôturés modifient les sensibilités. L'effet position se répartit donc par trade.

**Exemple (le run) :** le jour du gros trade client, le capital monte de 28,5 M€, dont 28,7 M€ d'effet position, entièrement dû à ce trade : vega +13,1 M€, delta +8,8 M€, curvature +6,6 M€.

---

## 6. La discontinuité de la formule réglementaire

C'est un point fin que l'outil a révélé.

**Le mécanisme.** Dans un bucket de curvature, on garde $S_b = \sum CVR^+$ si $K_b^+ > K_b^-$, sinon $S_b = \sum CVR^-$. Au moment où $K_b^+$ et $K_b^-$ se croisent, $K_b$ reste continu, mais **$S_b$ saute** d'une somme à l'autre. Comme $S_b$ entre dans le terme croisé $\gamma\,S_b\,S_c\,\psi$, **le capital saute aussi**.

**La conséquence.** Une fonction qui saute n'a pas de dérivée au point de saut : aucune méthode fondée sur le gradient ne peut attribuer ce saut à un facteur. On le mesure donc à part :

$$
\text{saut de formule} = \big(C(b) - C(a)\big) - \sum_j \text{attribution}_j
$$

**Dans le run :** ce résidu est non nul 10 jours sur 60, avec un maximum de 87 k€, petit devant les variations de plusieurs millions.

**En entretien :** « La formule SBM n'est pas continue : la sélection du scénario de curvature peut faire sauter le capital sans que rien de significatif n'ait bougé. Je l'isole dans l'explication plutôt que de le répartir arbitrairement. »

---

## 7. La couverture optimale en capital

### 7.1 L'objectif

$$
f(h) = \underbrace{10\,\% \times C(x + H^\top h)}_{\text{coût annuel du capital}} + \underbrace{\sum_j c_j\,|h_j|}_{\text{coût de transaction}}
$$

- **10 %**, c'est le taux de rendement exigé sur les fonds propres (*hurdle rate*). Immobiliser 1 M€ de capital pendant un an « coûte » environ 100 k€.
- **$c_j$**, c'est la demi-fourchette bid-ask : 0,25 pb sur un taux de swap, 2 pb sur un forward, 0,5 point de vol sur une option.
- **$|h|$** est remplacé par $\sqrt{h^2 + \varepsilon^2}$ pour rester dérivable en 0.

### 7.2 Adam

Pour chaque itération $t$, avec $g_t = \nabla f(h_t)$ :

$$
m_t = 0{,}9\,m_{t-1} + 0{,}1\,g_t, \qquad v_t = 0{,}999\,v_{t-1} + 0{,}001\,g_t^2, \qquad h_{t+1} = h_t - \eta\,\frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon}
$$

Les variables sont mises à l'échelle (1 M€ de notionnel pour les swaps, 100 contrats pour les options) pour que toutes soient de l'ordre de 1.

### 7.3 Le résultat

| | Capital |
|---|---|
| Sans couverture | 96,6 M€ |
| Couverture classique (delta + DV01) | 84,0 M€ (−13 %) |
| Couverture optimisée | **30,0 M€ (−69 %)** |

**Pourquoi la couverture classique fait si peu :** le capital est dominé par la vega et la curvature. Des instruments linéaires (forwards, swaps) ne peuvent pas les réduire.

**Ce que trouve l'optimiseur :** racheter environ 7 500 puts SX5E proches de ceux vendus au client. C'est l'intuition d'un trader, retrouvée par une descente de gradient. Il y ajoute des calls et un straddle de swaptions pour réduire vega et curvature.

**La limite :** l'objectif est non convexe et non lisse. La solution est bonne, mais rien ne garantit que ce soit l'optimum global.

---

## 8. La validation

1. **Deux implémentations indépendantes.** Le moteur JAX vectorisé est comparé à une version en boucles (`capital/reference.py`) qui recalcule chaque pondération et chaque corrélation à partir des fonctions scalaires. L'accord est à $10^{-10}$ près en relatif, sur 8 portefeuilles aléatoires couvrant toutes les classes de risque.
2. **Des cas calculés à la main :** l'exemple 1.2, la spécification alternative, le bucket 11, ψ et la sélection de côté.
3. **Des propriétés mathématiques :** l'homogénéité $C(2{,}5x) = 2{,}5\,C(x)$ et l'identité d'Euler, au niveau des facteurs et des trades.
4. **Les sensibilités contre les bumps réglementaires :** GIRR delta contre un bump de 1 pb, delta action contre un bump de 1 %, vega contre vega × vol, CVR contre une réévaluation à ±15 %.
5. **Des identités de pricing :** la parité call-put, un swap au taux pair qui vaut 0, et payer − receiver = annuité × (F − K).

---

## 9. Questions d'entretien probables

**« Pourquoi trois scénarios de corrélation ? »**
Parce que les corrélations sont incertaines en période de stress. Le régulateur demande le capital le plus élevé des trois. Pour un book couvert, c'est souvent le scénario bas qui mord, parce qu'il réduit les compensations.

**« Qu'est-ce que la curvature capture que le delta ne capture pas ? »**
La perte non linéaire lors d'un grand mouvement : le gamma négatif d'un vendeur d'options. Un acheteur d'options a un CVR négatif et ne paie pas de charge de curvature.

**« Comment allouez-vous le capital aux trades ? »**
Par Euler : contribution = sensibilités du trade × capital marginal. Comme le capital est homogène de degré 1, les contributions s'additionnent exactement au total, et une couverture reçoit une contribution négative.

**« Le capital a monté de 9 M€ hier. Pourquoi ? »**
Je sépare l'effet position et l'effet marché, puis je répartis chacun par facteur de risque avec les gradients intégrés. Hier : effet marché uniquement, vega actions +9,8 M€, en partie compensée par la curvature (−2,8 M€), parce que la vol plus élevée lisse la convexité des options.

**« La formule SBM est-elle continue ? »**
Non. La sélection haut/bas de la curvature fait sauter $S_b$, donc le capital. Je mesure ce saut séparément.

**« Pourquoi JAX ? »**
Pour la différentiation automatique : les sensibilités par AAD, le gradient du capital pour Euler et les gradients intégrés, et l'optimisation de la couverture, le tout avec le même code.

**« Quelles sont les limites ? »**
Pas de CSR, de commodities, de DRC ni de RRAO. Swaps mono-courbe. Une interprétation conservatrice du choc de curvature GIRR (1,7 % sans réduction √2). Des données simulées. Ce n'est pas un moteur réglementaire validé.

### Le projet en 30 secondes

> « J'ai codé l'approche standard FRTB (SBM) en JAX, pour qu'elle soit différentiable. Les sensibilités sont calculées par AAD, et le moteur est validé contre une seconde implémentation indépendante. Le gradient du capital me donne trois outils : l'allocation exacte du capital par trade (Euler), l'explication de chaque variation quotidienne par facteur de risque (gradients intégrés), et une couverture qui réduit le capital de 69 % là où le hedge delta classique n'en retire que 13 %. J'ai aussi mis en évidence que la formule réglementaire est discontinue à cause de la curvature, et je mesure ces sauts séparément. »
