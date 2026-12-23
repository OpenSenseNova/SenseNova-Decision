// gr.HTML provides element, props and watch. Only the active question's fields
// are mounted. Keep every question in the value sent by the single Run button.
const root = element.querySelector(".editor");
const tr = (zh, en) => props.lang_code === "zh" ? zh : en;
const types = props.question_types;
let rows, active;
const drafts = new WeakMap();

function node(tag, cls, text) {
    const el = document.createElement(tag);
    if (cls) el.className = cls;
    if (text !== undefined) el.textContent = text;
    return el;
}

function button(text, cls, click, label) {
    const el = node("button", cls, text);
    el.type = "button";
    el.addEventListener("click", click);
    if (label) el.setAttribute("aria-label", label);
    return el;
}

function input(value, name, update, placeholder = "", multiline = false) {
    const el = node(multiline ? "textarea" : "input");
    el.value = value;
    el.placeholder = placeholder;
    el.setAttribute("aria-label", name);
    if (multiline) el.rows = 2;
    el.addEventListener("input", () => {
        update(el.value);
        save();
    });
    return el;
}

function field(title, control) {
    const label = node("label", "field");
    label.append(node("span", "", title), control);
    return label;
}

function unique(prefix, ids) {
    let n = 1;
    while (ids.includes(prefix + n)) n++;
    return prefix + n;
}

function save() {
    // Rows retain unfinished or repeated IDs until the server can validate them.
    props.value = JSON.stringify(rows);
}

function blank(type) {
    if (type === "choice") return [["a", ""], ["b", ""]];
    if (type === "score") return ["", ""];
    if (type === "noul") return {false: "", true: ""};
}

function criteriaFor(q) {
    const area = node("div", "criteria");
    const heading = node("div", "criteria-head");
    heading.append(node("span", "", "Criteria"));
    area.append(heading);
    if (q.type === "noul") {
        heading.append(node("small", "", tr("可选", "Optional")));
        for (const key of ["false", "true"]) {
            const line = node("div", "criterion binary");
            const hint = key === "true" ? tr("成立条件", "When true") : tr("不成立条件", "When false");
            line.append(node("span", "", key), input(q.criteria[key], key, v => q.criteria[key] = v, hint, true));
            area.append(line);
        }
        return area;
    }

    const choice = q.type === "choice";
    const items = q.criteria;
    const add = button(choice ? tr("＋ 添加选项", "+ Add option") : tr("＋ 添加等级", "+ Add level"), "add-criterion", () => {
        items.push(choice ? [unique("option_", items.map(pair => pair[0])), ""] : "");
        save();
        draw();
        root.querySelector(".criterion:last-child textarea").focus();
    });
    add.disabled = items.length >= (choice ? 255 : 10);
    if (!choice) heading.append(node("small", "", tr("从低到高", "Low to high")));
    heading.append(add);
    items.forEach((item, i) => {
        const line = node("div", "criterion " + (choice ? "option" : "level"));
        if (choice) {
            line.append(input(item[0], "Option ID " + (i + 1), v => item[0] = v, "ID"),
                        input(item[1], "Option " + (i + 1), v => item[1] = v, tr("选项描述", "Description"), true));
        } else {
            line.append(node("span", "", i), input(item, "Level " + i, v => items[i] = v, tr("等级描述", "Description"), true));
        }
        const remove = button("−", "remove-criterion", () => {
            items.splice(i, 1);
            save();
            draw();
        }, choice ? tr("删除选项 ", "Remove option ") + (i + 1) : tr("删除等级 ", "Remove level ") + i);
        remove.disabled = items.length <= 2;
        line.append(remove);
        area.append(line);
    });
    return area;
}

function draw() {
    const q = rows[active];
    const heading = node("div", "editor-head");
    heading.append(node("h2", "", "Questions"), button(tr("＋ 添加问题", "+ Add question"), "add-question", () => {
        const id = unique("q", rows.map(row => row.id.trim()));
        rows.push({id, instructions: "", type: "choice", criteria: blank("choice")});
        active = rows.length - 1;
        save();
        draw();
        root.querySelector(".identity input").select();
    }));
    const navigation = node("div", "question-nav");
    const list = node("div", "question-list");
    list.setAttribute("role", "group");
    list.setAttribute("aria-label", "Questions");
    rows.forEach((row, i) => {
        const select = button("", "question-link", () => {
            active = i;
            draw();
            root.querySelector("[aria-pressed=true]").focus();
        });
        select.setAttribute("aria-pressed", String(active === i));
        select.title = row.id;
        select.append(node("span", "", String(i + 1).padStart(2, "0")), node("b", "", types[row.type]));
        list.append(select);
    });
    navigation.append(list);
    if (rows.length > 1) {
        const label = tr("删除当前问题", "Remove question");
        const remove = button("", "remove-question", () => {
            rows.splice(active, 1);
            active = Math.min(active, rows.length - 1);
            save();
            draw();
            root.querySelector("[aria-pressed=true]").focus();
        }, label);
        remove.title = label;
        navigation.append(remove);
    }
    const identity = node("div", "identity");
    const id = input(q.id, "Question ID", value => {
        q.id = value;
        list.children[active].title = value;
    }, "ID");
    const type = node("select");
    type.setAttribute("aria-label", "Type");
    for (const [key, name] of Object.entries(types)) {
        type.add(new Option(name, key, false, key === q.type));
    }
    type.addEventListener("change", () => {
        // Switching types must neither lose prior edits nor submit stale criteria.
        const cache = drafts.get(q) || {};
        cache[q.type] = q.criteria;
        drafts.set(q, cache);
        q.type = type.value;
        q.criteria = cache[q.type] ?? blank(q.type);
        save();
        draw();
        root.querySelector("select").focus();
    });
    identity.append(field("Question ID", id), field("Type", type));
    const hints = {
        choice: tr("填写问题", "Enter a question"),
        score: tr("描述评分任务", "Describe what to score"),
        noul: tr("填写待判断真假的陈述", "Enter a statement to evaluate"),
        bbox: tr("描述要框选的物体", "Describe the object to locate"),
        temporal_grounding: tr("描述要定位的事件", "Describe the event to locate")
    };
    const instructions = input(q.instructions, "Instructions", v => q.instructions = v, hints[q.type], true);
    root.replaceChildren(heading, navigation, identity, field("Instructions", instructions));
    if (q.criteria) root.append(criteriaFor(q));
}

function load() {
    const questions = JSON.parse(props.value);
    rows = Array.isArray(questions) ? questions : Object.entries(questions).map(([id, q]) => ({
        id, type: q.type, instructions: q.instructions,
        criteria: q.type === "choice" ? Object.entries(q.criteria) : q.criteria ?? blank(q.type)
    }));
    active = 0;
    draw();
}

load();
watch("value", load);
