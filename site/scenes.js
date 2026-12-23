// The drawings, written as short text. How to write one:
//   key column row kind Title | small text          a box. Kinds: v m c a t (colours), you, q, store, or - for plain
//   = a>b a-b a~b a>b:label                         lines. "a>b" in a step adds its own line
//   # Heading                                       a list under the drawing
//   * a>b @c,d !c:ok "label" | What happens         a step: go from a to b, light c and d, mark c (ok bad off wait), send a label
//     … << one ;; two    or    … <<= start afresh   write into the list
const read = (text) => {
  const scene = { boxes: {}, lines: [], steps: [] };
  for (const row of text.trim().split("\n").map((r) => r.trim()).filter(Boolean)) {
    if (row[0] === "=") scene.lines.push(...row.slice(1).trim().split(/\s+/).map((l) => l.replaceAll("_", " ")));
    else if (row[0] === "#") scene.panel = row.slice(1).trim();
    else if (row[0] === "*") {
      const cut = row.indexOf("|"), head = row.slice(1, cut), [text, list] = row.slice(cut + 1).split("<<").map((t) => t.trim()), step = { text };
      const say = head.match(/"([^"]*)"/); if (say) step.say = say[1];
      for (const word of head.replace(/"[^"]*"/, "").trim().split(/\s+/).filter(Boolean)) {
        if (word[0] === "@") step.on = word.slice(1).split(",");
        else if (word[0] === "!") step.mark = Object.fromEntries(word.slice(1).split(",").map((m) => m.split(":")));
        else if (word === "fresh") step.fresh = true;
        else step.go = word;
      }
      if (list) step[list[0] === "=" ? "set" : "add"] = list.replace(/^=/, "").split(";;").map((t) => t.trim());
      scene.steps.push(step);
    } else {
      const [, key, x, y, kind, name, sub] = row.match(/^(\w+) ([\d.]+) ([\d.]+) (\S+) ([^|]*?)\s*(?:\|\s*(.*))?$/);
      scene.boxes[key] = [+x, +y, name, sub || "", kind === "-" ? "" : kind];
    }
  }
  const has = (go) => scene.lines.some((l) => { const [, a, how, b] = l.match(/^(\w+)([>~-])(\w+)/); return go === `${a}>${b}` || (how === "-" && go === `${b}>${a}`); });
  for (const { go } of scene.steps) if (go && !has(go)) scene.lines.push(go);
  return scene;
};

const TEXT = {
"rules-or-examples": `
person 0 0 you You | write the rules
rules 1 0 a Rules | “winner” means spam
mails 0 1 store 10,000 mails | marked by people
learn 1 1 v Learning | looks for patterns
model 2 1 v Model | a function with numbers
new 2 0 q New mail | “You have w0n!!”
* person>rules "if …" | *Writing rules.* You think of a sign of spam and write it down.
* rules>new !new:bad "no rule" | A new trick appears: “w0n” instead of “won”. No rule fits, and you have to write another.
* mails>learn "examples" | *Showing examples.* Nobody writes a rule. The program gets mails with the right answer.
* learn>model "numbers" | It changes its numbers until its answers match the examples.
* model>new !new:ok "98% spam" | The model has seen many odd spellings. It judges the new mail without a new rule.`,
"ai-map": `
ai 0 0 v AI | machines doing clever tasks
ml 1 0 v Machine learning | learns from data
dl 2 0 v Deep learning | networks with many layers
gen 2 1 m Generative AI | creates text and images
llm 1 1 m Language models | predict text
agent 0 1 m Agents | models that use tools
ds 1 2 a Data science | questions and decisions
= ds-ml
* @ai | *AI* is the widest circle. It includes hand-written rules, search and planning.
* ai>ml | *Machine learning* is the part that learns from data instead of following written rules.
* ml>dl | *Deep learning* is machine learning with large neural networks.
* dl>gen | *Generative AI* is deep learning that makes new things.
* gen>llm | *Language models* are generative models for text.
* llm>agent | An *agent* is a language model that works with tools, step by step.
* ds>ml | *Data science* stands beside them. It borrows machine learning when a question needs it.`,
"kinds-of-learning": `
sup 0 0 v Supervised | examples with answers
house 1 0 store House, price | 80 m² → 210,000
price 2 0 - Predicts | the price of a new house
uns 0 1 t Unsupervised | examples without answers
shop 1 1 store Purchases | no labels at all
groups 2 1 - Finds | groups that belong together
rl 0 2 c Reinforcement | trial and reward
game 1 2 store Moves in a game | won or lost
policy 2 2 - Learns | which move to make
* sup>house | *Supervised:* each example comes with the right answer.
* house>price | From many pairs, it learns to answer for cases it hasn’t seen.
* uns>shop | *Unsupervised:* there are only the examples. Nobody says what to look for.
* shop>groups | It finds structure by itself, such as groups of similar customers.
* rl>game | *Reinforcement:* the agent acts, and only learns how well it went.
* game>policy | After many games, it prefers the moves that led to a win.`,
"project-loop": `
q 0 0 v Question | which decision changes?
data 1 0 t Data | get it, check it
explore 2 0 t Explore | look and clean
model 2 1 v Model | simple first
test 1 1 a Evaluate | on unseen data
run 0 1 c Run and watch | the world changes
* @q | Start with the *decision*, not with the model.
* q>data | Get the data you would really have at that moment.
* data>explore | Look at it. Most surprises are found here.
* explore>model | Try the simplest thing first, so you have something to beat.
* model>test | Test on data that the model has never seen.
* test>explore "not good enough" | Usually you go back. A mistake points to missing data or a better feature.
* test>run "good enough" | Then real people use it, and you watch how it does.
* run>q | What you see leads to the next question. The circle starts again.`,
"broadcasting": `
a 0 0 v (3, 1) | a column of three
b 0 1 t (4,) | a row of four
b1 1 1 t (1, 4) | a 1 is added on the left
a2 1 0 v (3, 4) | the column is repeated
b2 2 1 t (3, 4) | the row is repeated
sum 2 0 a (3, 4) | added place by place
* @a,b | Two arrays with different shapes. Can they be added?
* b>b1 | Fewer dimensions? NumPy adds a 1 on the *left*.
* a>a2 "1 → 4" | Compare from the right: 1 against 4. The 1 is stretched to 4.
* b1>b2 "1 → 3" | Next pair: 3 against 1. Again the 1 is stretched.
* a2>sum | Now both are (3, 4) and can be added.
* b2>sum | Nothing was really copied. NumPy only reads the same numbers again.`,
"group-by": `
table 0 1 store All orders | 6 rows
ann 1 0 v Ann | 20, 35
ben 1 1 t Ben | 10
eva 1 2 c Eva | 5, 5, 30
sa 2 0 v 55 | sum for Ann
sb 2 1 t 10 | sum for Ben
se 2 2 c 40 | sum for Eva
out 3 1 store Result | 3 rows
* @table | One row for each order. We want one row for each customer.
* table>ann | *Split:* all rows with the same name go together.
* table>ben | One small table for each name …
* table>eva | … until every row has its place.
* ann>sa @sb,se | *Apply:* the same calculation runs on each group.
* sa>out @sb,se | *Combine:* the results become a new table, with one row for each group.`,
"matrix-multiply": `
r1 0 0 v Row 1 | 1  2
r2 0 1 v Row 2 | 3  4
c1 1 0 t Column 1 | 5  7
c2 1 1 t Column 2 | 6  8
o11 2 0 a ? | row 1, column 1
o12 3 0 a ? | row 1, column 2
o21 2 1 a ? | row 2, column 1
o22 3 1 a ? | row 2, column 2
# The result
* @r1,c1,o11 | Row 1 with column 1: multiply in pairs, then add. << 1·5 + 2·7 = *19*
* @r1,c2,o12 | The same row with column 2. << 1·6 + 2·8 = *22*
* @r2,c1,o21 | Now row 2 with column 1. << 3·5 + 4·7 = *43*
* @r2,c2,o22 | And row 2 with column 2. Each number is one dot product. << 3·6 + 4·8 = *50*`,
"chain-rule": `
x 0 0 v x = 2
w 0 1 v w = 3
m 1 0.5 a times | 6
b 1 1.5 v b = 1
p 2 0.5 a plus | 7
l 3 0.5 c square | loss 49
= x>m w>m m>p b>p p>l l>p p>m p>b m>w m>x
# How strongly does the loss change?
* @x,w,m | *Forward:* 2 times 3 is 6.
* p>l @m,b | Plus 1 is 7. Squared, that is a loss of 49.
* l>p | *Backward:* the slope of a square is 2 · 7 = 14. << by the sum: *14*
* p>b | A plus passes the slope on unchanged. << by b: *14*
* p>m | So the other input gets 14 as well. << by the product: *14*
* m>w | A product passes on the slope times the *other* input: 14 · 2. << by w: *28*
* m>x | And for x: 14 · 3. << by x: *42*`,
"causal-shapes": `
z1 1 0 a Heat | common cause
a1 0 0 v Ice cream
b1 2 0 c Drownings
a2 0 1 v Exercise
z2 1 1 a Weight | on the way
b2 2 1 c Blood pressure
a3 0 2 v Talent
z3 1 2 a Fame | common effect
b3 2 2 c Looks
* z1>a1 | *Fork:* hot days sell more ice cream …
* z1>b1 | … and bring more people to the water. The two are linked, but neither causes the other. Hold heat constant, and the link is gone.
* a2>z2 | *Chain:* exercise lowers weight …
* z2>b2 | … and that lowers blood pressure. Holding weight constant would hide a real effect.
* a3>z3 | *Collider:* talent can lead to fame …
* b3>z3 | … and so can looks. The two have nothing to do with each other. Look only at famous people, and a false link appears.`,
"map-reduce": `
text 0 1 store Text | too large for one
m1 1 0 v Computer 1 | cat 2, dog 1
m2 1 1 v Computer 2 | cat 1, dog 3
m3 1 2 v Computer 3 | cat 4
r1 2 0.5 t “cat” | 2 + 1 + 4
r2 2 1.5 t “dog” | 1 + 3
= m2>r1 m2>r2 m3>r1
* text>m1 | *Split:* each computer gets a part of the text.
* text>m2 @m3 | They all work at the same time.
* @m1,m2,m3 | *Map:* each counts the words in its own part.
* m1>r1 @m2,m3 "cat" | *Shuffle:* all counts for “cat” travel to one place. This is the slow part.
* m1>r2 @m2 "dog" | The counts for “dog” go to another.
* @r1,r2 | *Reduce:* add them up. cat 7, dog 4.`,
"cross-validation": `
f1 0 0 - Part 1
f2 1 0 - Part 2
f3 2 0 - Part 3
f4 3 0 - Part 4
f5 4 0 - Part 5
mean 2 1 a Average | and spread
# Scores
* @f1 !f1:wait,f2:ok,f3:ok,f4:ok,f5:ok fresh | Round 1: train on parts 2 to 5, test on part 1. << 0.91
* @f2 !f2:wait,f1:ok,f3:ok,f4:ok,f5:ok fresh | Round 2: a *new* model, tested on part 2. << 0.86
* @f3 !f3:wait,f1:ok,f2:ok,f4:ok,f5:ok fresh | Round 3. << 0.93
* @f4 !f4:wait,f1:ok,f2:ok,f3:ok,f5:ok fresh | Round 4. << 0.89
* @f5 !f5:wait,f1:ok,f2:ok,f3:ok,f4:ok fresh | Round 5. Every example was in the test exactly once. << 0.91
* @mean fresh | The average is steadier than one split, and the spread shows how much luck is involved. << *0.90 ± 0.02*`,
"tree-growing": `
all 1.5 0 store 100 customers | 40 cancel
q1 1.5 1 a Contract < 1 year? | best first question
no 0.5 2 t 60 customers | 6 cancel
yes 2.5 2 v 40 customers | 34 cancel
q2 2.5 3 a More than 3 calls? | next question
l1 1.5 4 v 10 customers | 5 cancel
l2 3.5 4 c 30 customers | 29 cancel
* @all | Before the first question, the group is mixed: 40 of 100 cancel.
* all>q1 | Try every question. The length of the contract separates best.
* q1>no "no" | On this side, almost all stay. Pure enough: this is a leaf.
* q1>yes "yes" | On this side, most cancel.
* yes>q2 | Ask again, only for this group.
* q2>l1 "no" | Ten customers, half and half. Too few to split further.
* q2>l2 "yes" | Almost all cancel. A new customer walks down from the top and gets the answer of the leaf.`,
"forest-vote": `
data 0 1 store Data
t1 1 0 v Tree 1 | its own sample
t2 1 1 v Tree 2 | another sample
t3 1 2 v Tree 3 | another sample
vote 2 1 a Vote | 2 : 1
* data>t1 | Tree 1 gets a random sample, and may use only some features at each split.
* data>t2 | Tree 2 gets another sample. So it makes other mistakes.
* data>t3 | The same for tree 3, and for hundreds more.
* t1>vote "cancels" | A new customer. Each tree gives its opinion.
* t2>vote "stays" | This one is wrong …
* t3>vote !vote:ok "cancels" | … but it’s outvoted. Different mistakes cancel each other out.`,
"stacking": `
data 0 1 store Example
f 1 0 v Forest | 0.70
b 1 1 v Boosting | 0.82
k 1 2 v Neighbours | 0.40
meta 2 1 m Small model | whom do I trust?
out 3 1 a 0.79 | final answer
* data>f @b,k | Three very different models judge the same example.
* f>meta | Their answers are the *input* of a small second model.
* b>meta | In training, it learned that boosting is usually right …
* k>meta | … and that the neighbours deserve little weight.
* meta>out | The result is better than any one of them, if their mistakes differ.`,
"rolling-origin": `
jan 0 0 - January
feb 1 0 - February
mar 2 0 - March
apr 3 0 - April
may 4 0 - May
# Error in the test month
* @apr !jan:ok,feb:ok,mar:ok,apr:wait,may:off fresh | Train on January to March, and test on April. May doesn’t exist yet. << April: 8%
* @may !jan:ok,feb:ok,mar:ok,apr:ok,may:wait fresh | Move the border: now April is known, and May is the test. << May: 11%
* @jan,feb,mar,apr,may fresh | The future never helps to predict the past, just as in real life. << Average: *9.5%*`,
"factorisation": `
users 0 0 v 1,000 people | 20 numbers each
items 0 1 t 500 films | 20 numbers each
u 1 0 v Ann | likes action: 0.9
i 1 1 t “Fast Cars” | is action: 0.8
dot 2 0.5 a Multiply, add | 0.9 · 0.8 + …
cell 3 0.5 store Empty cell | 4.6 stars
* @users,items | The big table has 500,000 cells, most of them empty. Two thin ones have only 30,000 numbers.
* users>u | Each person has a short row: *what do I like?*
* items>i | Each film has one of the same length: *what am I?*
* u>dot @i | Do they fit? The dot product says so.
* dot>cell !cell:ok | That fills a cell nobody has rated. The numbers were learned from the few that are known.`,
"recommender-stages": `
all 0 0 store 10,000,000 | everything
ret 1 0 t Retrieve | fast and rough
c500 2 0 - 500 | candidates
rank 2 1 v Rank | slow and exact
c50 1 1 - 50 | sorted
rules 0 1 a Rules | variety, freshness
ten 0 2 you 10 | on the screen
* all>ret | You have about 200 milliseconds. No careful model can look at ten million things.
* ret>c500 | A quick search by vectors leaves 500 that might fit.
* c500>rank | Now there’s time for a careful model with many features.
* rank>c50 | It sorts them by how likely you are to be pleased.
* c50>rules | Not ten times the same, nothing already seen, something new.
* rules>ten | Ten remain.`,
"xor-network": `
a 0 0 v A
b 0 1 v B
or 1 0 a At least one | A + B > 0.5
and 1 1 a Both | A + B > 1.5
out 2 0.5 c One, not both | first − 2 · second > 0.5
= a>or b>or a>and b>and
# A, B → result
* @a,b | One neuron draws one line. No single line separates “one, not both”.
* a>or @b | The first hidden neuron asks: is *at least one* on?
* b>and @a | The second asks: are *both* on?
* or>out | The last one says yes if the first is on …
* and>out | … and the second is not. << 0, 0 → 0 ;; 1, 0 → 1 ;; 0, 1 → 1 ;; 1, 1 → 0`,
"backprop": `
x 0 0.5 store Input
h1 1 0 v Neuron 1 | weight 0.5
h2 1 1 v Neuron 2 | weight 2.0
o 2 0.5 a Output | 0.3
l 3 0.5 c Loss | should be 1
= x>h1 x>h2 h1>o h2>o o>l l>o o>h1 o>h2
* x>h1 @h2 | *Forward:* the input goes through the first layer.
* h1>o @h2 | The output adds up what the neurons say.
* o>l !l:bad | The answer was 0.3 and should be 1. That is the loss.
* l>o "−1.4" | *Backward:* “a larger output would have been better, by this much.”
* o>h2 "−2.8" | The blame is shared out by weight. The connection with weight 2.0 gets a large part …
* o>h1 "−0.7" | … and the one with 0.5 a small part. Now every weight knows its slope.`,
"training-loop": `
data 0 0 store Batch | 64 examples
model 1 0 v Forward | make a guess
loss 2 0 c Loss | how wrong?
back 2 1 a Backward | who is to blame?
step 1 1 t Step | change the weights
zero 0 1 - Clear | forget old gradients
* data>model | Take a small batch of examples, and let the model guess.
* model>loss | Compare with the right answers: one number for “how wrong”.
* loss>back | Go backwards. Every weight gets its gradient.
* back>step | The optimiser moves each weight a little way downhill.
* step>zero | Set the gradients to zero, or they’ll be added to the next ones.
* zero>data | Next batch. After all batches, one *epoch* is over.`,
"norms": `
a1 0 0 - Example 1 | red
a2 1 0 - Example 1 | green
a3 2 0 - Example 1 | blue
b1 0 1 - Example 2 | red
b2 1 1 - Example 2 | green
b3 2 1 - Example 2 | blue
c1 0 2 - Example 3 | red
c2 1 2 - Example 3 | green
c3 2 2 - Example 3 | blue
* @a1,a2,a3,b1,b2,b3,c1,c2,c3 | A batch of three examples, each with three channels.
* @a1,b1,c1 | *Batch norm* takes one channel across *all examples*. So the others in the batch have an influence.
* @a2,b2,c2 | Then the next channel. With tiny batches, these averages are shaky.
* @a1,a2,a3 | *Layer norm* takes one example across *all channels*. The others don’t matter.
* @b1,b2,b3 | That is why it works for texts of any length and any batch size.`,
"dropout": `
i1 0 0 - Input
i2 0 1 - Input
h1 1 0 v Neuron 1
h2 1 1 v Neuron 2
h3 1 2 v Neuron 3
o 2 1 a Output
= i1-h1 i1-h2 i1-h3 i2-h1 i2-h2 i2-h3 h1-o h2-o h3-o
* @h1,h3 !h2:off fresh | Batch 1: neuron 2 is switched off at random. The others have to manage.
* @h2,h3 !h1:off fresh | Batch 2: now neuron 1 is missing. So nobody can rely on one partner.
* @h2 !h1:off,h3:off fresh | Batch 3: only one is left.
* @h1,h2,h3 fresh | When it’s used for real, *all* are on. It acts like the average of many networks.`,
"data-parallel": `
data 0 1 store Batch of 256
g1 1 0 v Card 1 | model, 64 examples
g2 1 1 v Card 2 | model, 64 examples
g3 1 2 v Card 3 | model, 64 examples
sum 2 1 a Average | the gradients
* data>g1 @g2,g3 | Each card has the *same* model and gets *different* examples.
* @g1,g2,g3 | All calculate their own gradient at the same time.
* g1>sum @g2,g3 | The gradients are averaged over all cards.
* sum>g2 @g1,g3 | Everyone gets the average and takes the same step. So the copies stay the same.`,
"convolution": `
img 0 0 store Image | rows of numbers
patch 1 0 t Patch | 0 0 9 / 0 0 9 / 0 0 9
kernel 1 1 v Kernel | −1 0 1, three times
sum 2 0 a Multiply, add | 27
map 3 0 store Feature map | where are edges?
# Feature map, first row
* img>patch | Look at a small window of the image, 3 × 3 pixels.
* kernel>sum @patch | Multiply each pixel with the number at the same place in the kernel. Add up.
* sum>map "27" | Dark on the left and bright on the right gives a large number: an edge! << 0 · *27*
* img>patch "one step right" | Move the window by one pixel. The kernel stays the same.
* sum>map @patch,kernel | The whole image is searched for the same pattern, with only nine weights. << 0 · 27 · *27* · 0`,
"residual": `
x 0 0 v x
f1 1 0 a Layer
f2 2 0 a Layer
add 3 0 t Plus | x + f(x)
skip 1.5 1 v Shortcut | x, unchanged
* x>f1 | The input goes through the layers …
* f1>f2 | … which only have to learn what should *change*.
* x>skip | At the same time, it takes the shortcut.
* skip>add @f2 | Both are added. If the layers have nothing to say, they output 0, and x stays as it is.
* @add,skip,x | On the way back, the gradient takes the shortcut too, and reaches the first layers in full.`,
"transfer": `
photos 0 0 store Millions of photos | 1,000 classes
body 1 0 v Body | edges, textures, parts
head 2 0 a Old head | 1,000 classes
mine 0 1 store Your 200 photos | 3 kinds of leaves
new 2 1 t New head | 3 classes
* photos>body | Someone trained a large network on millions of photos.
* body>head | The body learned to see. The head only names the 1,000 classes.
* @body,head !head:off,body:ok | Throw the head away, and keep the body. *Freeze* it.
* mine>body | Send your own photos through.
* body>new | Train only a small new head. That takes minutes.
* new>body !body:wait "small steps" | If you like, thaw the body and fine-tune everything with a tiny learning rate.
= new~body`,
"unet": `
d1 0 0 v Large | fine details
d2 0.5 1 v Medium
mid 1.5 2 a Small | the whole picture
u2 2.5 1 t Medium
u1 3 0 t Large | a mask for each pixel
* @d1 | The image comes in at full size.
* d1>d2 | It shrinks: fewer pixels, more meaning.
* d2>mid | At the bottom, the network knows *what* is there, but no longer exactly *where*.
* mid>u2 | Now it grows again.
* d2>u2 | A bridge brings the details from the way down.
* u2>u1 | Growing further …
* d1>u1 | … with a second bridge for the finest edges. Each pixel gets its label.`,
"vit": `
photo 0 0 store Photo | 224 × 224
cut 1 0 t 196 patches | 16 × 16 pixels
vec 2 0 v 196 vectors | one matrix for all
pos 2 1 a Position | row and column
tr 3 0 v Transformer | everyone looks at everyone
out 3 1 c “dog” | from the average
* photo>cut | Cut the photo into squares, like a jigsaw puzzle.
* cut>vec | Turn each square into a vector. Now it’s like a word.
* pos>vec | Add where it was, since a transformer doesn’t know the order.
* vec>tr | An ordinary transformer reads the “sentence”.
* tr>out | The average of all patches says what’s in the picture.`,
"clip": `
i1 0 0 t Photo: dog
i2 0 1 t Photo: boat
i3 0 2 t Photo: cake
t1 2 0 v “a brown dog”
t2 2 1 v “a sailing boat”
t3 2 2 v “birthday cake”
* @i1,i2,i3,t1,t2,t3 | Three photos and three sentences. Who belongs to whom?
* i1>t1 !t1:ok "pull together" | The dog and its sentence should lie close together …
* i1>t2 !t2:bad "push apart" | … and far from the boat …
* i1>t3 !t3:bad "push apart" | … and far from the cake.
* i2>t2 !t2:ok,t1:bad,t3:bad fresh "pull together" | The same for each photo, and the other way round for each sentence.
* @i3,t3 !t3:ok fresh | With thousands of pairs in a batch, the network learns what things look like *and* what they’re called.`,
"rnn": `
w1 0 1 t “not”
w2 1 1 t “bad”
w3 2 1 t “at all”
h1 0 0 v Memory 1 | “negation”
h2 1 0 v Memory 2 | “not bad”
h3 2 0 v Memory 3 | “praise”
out 3 0 a Positive
* w1>h1 | The first word changes the empty memory.
* h1>h2 | The memory moves on to the next step.
* w2>h2 | There it meets the second word. The *same* weights are used each time.
* h2>h3 @w3 | And again, for as many words as there are.
* h3>out | At the end, the memory stands for the whole sentence.
* h3>h2 "gradient" | In training, the gradient walks all the way back, and gets smaller with each step. That’s why old words are forgotten.
= h3~h2`,
"attention-translation": `
a 0 0 t die
b 1 0 t schwarze
c 2 0 t Katze
dec 1 1 v Writer | next word?
out 2.5 1 a Output
= a>dec b>dec c>dec
# Written so far
* a>dec @dec "80%" | First word: the writer looks mostly at “die”. << the
* b>dec "85%" | Second word: now “schwarze” matters. << black
* c>dec "90%" | Third word: “Katze”. << cat
* dec>out | It looked back at every step, so nothing had to be squeezed into one vector.`,
"self-attention": `
the 0 0 - The
animal 1 0 t animal
street 2 0 - street
it 1 1 v it | who am I?
new 2 1 a it, again | now “the animal”
= the>it animal>it street>it
# How well does the key fit?
* @it | “it” asks a question: its *query*. Every word has a label: its *key*.
* the>it @the | Compare the query with the first key. Hardly fits. << The: 5%
* street>it | A noun, but streets don’t get tired. << street: 15%
* animal>it "80%" | This fits very well. << animal: *80%*
* it>new | Mix the *values* by these shares. The new vector of “it” now contains a lot of “animal”.`,
"transformer-block": `
x 0 0 v Word vectors | the conveyor belt
n1 1 1 - Norm
att 2 1 t Attention | words talk
p1 3 0 a Plus
n2 3 1 - Norm
ff 3 2 c Feed-forward | each word thinks
p2 4 0 a Plus | to the next block
* x>n1 | Take a copy from the conveyor belt, and bring it to a healthy size.
* n1>att | Attention: each word collects information from the others.
* att>p1 | The result is *added* to the belt …
* x>p1 | … where the original has travelled along unchanged.
* p1>n2 | Again a copy, and again normalised.
* n2>ff | Now each word works on its own with what it has heard.
* ff>p2 | That is added as well.
* p1>p2 | The same block is repeated, dozens of times.`,
"families": `
a 0 0 - The
b 1 0 - cat
c 2 0 v sat
d 3 0 - down
enc 0.5 1 t Encoder | BERT
dec 2.5 1 m Decoder | GPT, Claude
* @enc,a,b,c,d | *Encoder:* “sat” may look at all words, on both sides. Good for understanding.
* @c,a,b !d:off | *Decoder:* “sat” may look only at what came before. “down” is hidden.
* @dec,d !d:wait | So the decoder can practise its one task: *what comes next?*
* @a,b,enc,dec fresh | *Both together:* one part reads the whole input, and the other writes. Good for translation.`,
"bpe": `
l 0 0 - l
o 1 0 - o
w 2 0 - w
e 3 0 - e
r 4 0 - r
we 2.5 1 v we | 14 times
wer 3 2 v wer | 11 times
lo 0.5 1 t lo | 8 times
all 1.75 3 a lower | one piece
# Rules learned
* @l,o,w,e,r | At first, a word is a row of letters.
* w>we @e | Which pair occurs most often in the whole text? Glue it. << w + e
* we>wer @r | Count again, and glue the next one. << we + r
* l>lo @o | And again. << l + o
* wer>all @lo | After enough rounds, frequent words are a single piece. Rare ones stay in parts. << lo + wer`,
"kv-cache": `
a 0 0 t The | key, value
b 1 0 t cat | key, value
c 2 0 t sat | key, value
q 3 0 v on | new word
cache 1 1 store Cache | kept in memory
out 3 1 a Next: “the”
* @a,b,c,q | Without a cache, every word is calculated again for each new one.
* a>cache @b,c | Keys and values of old words never change. So keep them.
* @q | For the new word, only *its* query, key and value are calculated.
* cache>q | It compares itself with all the stored keys. One row instead of a whole table.
* q>out | The next word is written …
* q>cache | … and the new key and value go into the cache. It grows with every word.
= q~cache`,
"moe": `
t 0 1 v Token | “Pune”
r 1 1 a Router | who should work?
e1 2 0 - Expert 1
e2 2 1 - Expert 2
e3 2 2 - Expert 3
sum 3 1 t Sum | 0.7 · E1 + 0.3 · E3
* t>r | A small router looks at the token.
* r>e1 "0.7" | It chooses the best expert …
* r>e3 !e2:off "0.3" | … and the second best. The others rest and cost no time.
* e1>sum @e3 | The two answers are mixed by their shares.
* @e2,r fresh | For the next token, others may be chosen. All must be ready in memory.`,
"vae": `
x 0 0 store Picture | 64 numbers
enc 1 0 v Encoder
mu 2 0 a Mean | where?
sd 2 1 a Spread | how sure?
z 3 0 c Random point | from the cloud
dec 3 1 v Decoder
out 3 2 store New picture
* x>enc | The encoder squeezes the picture …
* enc>mu | … into the centre of a small cloud …
* enc>sd | … and its size.
* mu>z @sd | Draw a random point from this cloud.
* z>dec | The decoder makes a picture from it.
* dec>out | It should resemble the original.
* @z,dec,out !x:off,enc:off,mu:off,sd:off | To *create*, forget the first half: draw a point from the bell curve and decode it.`,
"gan": `
z 0 0 - Random numbers
g 1 0 v Forger | generator
fake 2 0 c Fake
real 2 1 store Real pictures
d 3 0.5 t Detective | real or fake?
* z>g | The forger turns random numbers into a picture.
* g>fake | The first ones are awful.
* fake>d | The detective sees a fake …
* real>d | … and a real one, and learns to tell them apart.
* d>g "too smooth here" | Its gradient tells the forger what gave it away.
* @g,d | Both get better, until the detective can only guess.
= d~g`,
"diffusion": `
p0 0 0 store Picture
p1 1 0 - A little noise
p2 2 0 - Much noise
p3 3 0 - Pure noise
net 1.5 1 v Network | guess the noise
= p0>p1 p1>p2 p2>p3 p3~p2 p2~p1 p1~p0
* p0>p1 | *Forward:* add a little noise. This needs no learning.
* p2>p3 | After many steps, nothing is left of the picture.
* p1>net | *Training:* show the network a noisy picture. Which noise was added? We know the answer.
* p3>p2 @net | *Create:* begin with pure noise, and remove a little of the guessed noise.
* p2>p1 @net | Shapes appear first …
* p1>p0 @net | … then details. A picture that never existed.`,
"text-to-image": `
text 0 0 you “A fox in a raincoat”
enc 1 0 v Text encoder | words → vectors
noise 0 1 - Small noise | 128 × 128
den 1 1 m Denoiser | 20 steps
lat 2 1 a Small picture | in code
dec 3 1 t Decoder | makes it large
out 3 0 store Picture | 1024 × 1024
* text>enc | The sentence becomes vectors.
* noise>den | Start with noise in a *small* space. That saves most of the work.
* enc>den | At each step, every patch looks at the words.
* den>lat | Once with text, once without, and the difference is exaggerated: *guidance*.
* lat>dec | The finished code goes to the decoder.
* dec>out | It draws the large picture, once, at the end.`,
"random-walk": `
ann 0 0 v Ann
ben 1 0 v Ben
eva 0 1 v Eva
raj 2 0 t Raj
liv 2 1 t Liv
= ann-ben ann-eva ben-eva ben-raj raj-liv
# The walks, as sentences
* @ann | Begin with any person.
* ann>ben | Walk to a random friend …
* ben>eva | … and on to a friend of theirs. << Ann Ben Eva Ann
* raj>liv | Another walk on the other side. << Liv Raj Liv Raj
* @ann,ben,eva | Treat walks as sentences and train word vectors. Who appears together gets similar vectors.`,
"message-passing": `
a 0 0 c Ann | knows the news
b 1 0 - Ben
c 2 0 - Eva
d 3 0 - Raj
* @a | Only Ann knows something.
* a>b !b:ok "news" | Layer 1: everyone tells their neighbours. Ben knows it now.
* b>c !c:ok "news" | Layer 2: it reaches Eva, the friend of a friend.
* c>d !d:ok "news" | Layer 3: now Raj too. With 3 layers, you see 3 steps far.
* @a,b,c,d | With too many layers, everyone knows the same, and nobody is special any more.`,
"rl-loop": `
agent 0 0 c Agent | decides
env 2 0 t Environment | the world
state 1 1 store New state, reward
= agent>env env>state state>agent
* @agent | The agent sees the state: where is everything?
* agent>env "action" | It does something.
* env>state "+1" | The world changes, and there’s a reward, or not.
* state>agent | The agent learns: was that better than expected?
* @agent,env,state | Then again, thousands of times. The aim is the sum of all rewards, not the next one.`,
"td": `
home 0 0 v Leave work | guess: 30 min
road 1 0 v On the road | guess: 35 more
exit 2 0 v Exit | guess: 10 more
end 3 0 t At home
= road~home exit~road end~exit
# Total expected from the start
* @home | You leave work and expect 30 minutes. << 30
* home>road "10 min" | After 10 minutes, you’re in a jam: 35 more.
* road>home "+15" | So the first guess was too low: 10 + 35 = 45. Correct it *now*, not at home. << 45
* road>exit "20 min" | Off the motorway sooner than expected, and 10 minutes are left.
* exit>road "−5" | 20 + 10 = 30, not 35. This guess gets better too.
* exit>end "10 min" | Each guess has learned from the *next guess*. That’s temporal difference.`,
"dqn": `
env 0 0 t Game
net 1 0 c Network | learns
mem 0 1 store Memory | 20,000 moves
batch 1 1 - Mixed sample | 64 moves
tgt 2 0 a Slow copy | sets the goal
* net>env | The network plays, sometimes at random.
* env>mem | Each move is stored: state, action, reward, next state.
* mem>batch | Learn from a random mixture, not from the last moves in a row.
* batch>net | Compare the guess …
* tgt>net | … with the goal, which a *frozen* copy calculates.
* net>tgt "every 250 steps" | Only now and then does the copy get the new weights. So the goal holds still.
= net~tgt`,
"policy-gradient": `
s 0 0.5 store Situation
l 1 0 v Left | 50%
r 1 1 v Right | 50%
win 2 0 t Won | better than usual
lose 2 1 a Lost | worse than usual
# Chance of left and right
* @s,l,r | At first, the policy has no preference. << 50% : 50%
* s>l | It tries left, by chance …
* l>win !win:ok | … and wins.
* win>l "more of this" | Make “left” in this situation a bit more likely. << 58% : 42%
* r>lose !lose:bad @s | Another time, it goes right, and loses.
* lose>r "less of this" | So “right” gets less likely. After thousands of games, a clear habit has formed. << 64% : 36%
= win~l lose~r`,
"mcts": `
root 1.5 0 v Now | 10 visits
a 0.5 1 v Move A | 7 visits, 5 wins
b 2.5 1 v Move B | 3 visits, 1 win
c 0 2 a New position
end 0 3 t Play to the end | won
= root>a root>b a>c c>end end~c c~a a~root
* root>a "select" | *Select:* go down. A looks good, but B has seldom been tried. A formula weighs the two.
* a>c "expand" | *Expand:* add a position that was never seen.
* c>end "simulate" | *Simulate:* play on quickly to the end, or ask a network who is ahead.
* end>c "won" | *Back up:* carry the result up …
* c>a !a:ok "+1" | … along the whole path.
* a>root "8 visits, 6 wins" | After a thousand rounds, play the move with the most visits.`,
"drift": `
e1 0 0 t Expert | middle of the road
e2 1 0 t Expert
e3 2 0 t Expert
l1 0 1 v Learner | nearly the same
l2 1 1 a A little off
l3 2 1 c Off the road | never seen this
* e1>e2 | The expert always drives in the middle.
* e2>e3 | So the data shows only good situations.
* e1>l1 | The learner copies it well, almost …
* l1>l2 !l2:wait "small error" | … but a small error puts it into a slightly unusual place …
* l2>l3 !l3:bad "larger error" | … where it errs more. No example shows how to get back.
* e3>l3 !l3:ok "I would steer left" | *DAgger:* the expert says what to do in exactly these places.`,
"next-token": `
text 0 0 store “The cat sat on the”
model 1 0 v Model
probs 2 0 a mat 61% | sofa 22%, roof 9%
pick 2 1 c “mat” | drawn
= pick>text
# The text
* text>model | The whole text goes in. << The cat sat on the
* model>probs | Out comes a probability for *every* token in the vocabulary.
* probs>pick | Draw one of them.
* pick>text | Add it to the text. << The cat sat on the *mat*
* text>model @model | And again from the beginning, with one more token. Nothing else ever happens. << The cat sat on the mat *and*`,
"llm-stages": `
web 0 0 store Text | trillions of tokens
base 1 0 v Base model | continues any text
ex 0 1 store Good answers | thousands
chat 1 1 m Assistant | follows instructions
pref 0 2 store Votes and tests | millions of tries
good 1 2 t Finished model | helpful, reasons
* web>base | *Pretraining:* guess the next token. Months, and over 90% of the computing.
* base>chat | A base model knows a lot, but only continues text.
* ex>chat | *Instruction tuning* shows it what a good answer looks like.
* chat>good | Now it answers, not always well.
* pref>good | *Reinforcement:* people’s preferences and tasks that can be checked make it better.`,
"data-funnel": `
web 0 0 store The web | 100%
ext 1 0 - Extract text | menus out
rules 2 0 - Rules, language | junk out
dup 2 1 a Remove copies | the same text 300 times
qual 1 1 v Quality | a small judge
mix 0 1 t Training set | a few percent
* web>ext | Billions of pages, mostly menus, adverts and rubbish.
* ext>rules | Too short, too many symbols, the wrong language? Out.
* rules>dup | The same press release on 300 sites is kept once.
* dup>qual | A small model asks: could someone learn from this?
* qual>mix | What remains is mixed with code, mathematics and books. The rest is thrown away.`,
"lora": `
x 0 0 - Input | 4,096 numbers
w 1 0 store W, frozen | 16.8 million
out 2 0 a Plus | output
a 0.5 1 v A | 4,096 → 16
b 1.5 1 v B | 16 → 4,096
* x>w | The large matrix stays as it is. *Frozen*.
* w>out | Its result goes on as before.
* x>a | Beside it runs a small detour. A squeezes 4,096 numbers down to 16.
* a>b | B makes 4,096 of them again.
* b>out | Both are added. Only A and B are trained: 131,072 numbers instead of 16.8 million.`,
"rlhf": `
model 0 0 m Model
ab 1 0 - Two answers | A and B
person 2 0 you Person | “A is better”
rm 2 1 a Reward model | learns the taste
start 0 1 store Original | the brake
* model>ab | The model writes two answers to the same question.
* ab>person | A person says which is better. That is easier than writing one.
* person>rm | From many votes, a second network learns to give points.
* rm>model "8.2 points" | Now the model practises with the points, without people.
* start>model "not too far" | But it must stay close to the original. Otherwise it finds tricks that only impress the judge.`,
"grpo": `
task 0 1 store 17 · 24 = ?
a1 1 0 v Attempt 1 | 398
a2 1 1 v Attempt 2 | 20 · 24 − 72 = 408
a3 1 2 v Attempt 3 | 340
check 2 1 a Check | is it 408?
model 3 1 m Model | learns
* task>a1 @a2,a3 | One task, several attempts. Because of the randomness, they differ.
* a1>check !a1:bad | The check is plain code: compare the result.
* a2>check !a2:ok | This attempt calculated in steps, and was right.
* a3>check !a3:bad | Guessed, and wrong.
* check>model | Right attempts were better than the *average of the group*: more of those. Nobody told the model to calculate in steps.`,
"multimodal": `
photo 0 0 store Photo of a fridge
vit 1 0 t Vision network | 256 patches
proj 2 0 a Projector | translates
q 0 1 you “What can I cook?”
llm 2 1 m Language model
out 3 1 v “An omelette …”
* photo>vit | A vision network turns the photo into a few hundred vectors.
* vit>proj | They’re in the wrong “language”. The projector translates them.
* proj>llm | For the language model, they are now simply more tokens …
* q>llm | … next to the tokens of the question.
* llm>out | It answers as always: token by token.`,
"chat-memory": `
u1 0 0 you Question 1
a1 0 1 m Answer 1
u2 1 0 you Question 2
a2 1 1 m Answer 2
u3 2 0 you Question 3
model 3 0.5 v Model | remembers nothing
# Sent to the model
* @u1,model | First request: only question 1 is sent. << =100 tokens
* @u1,a1,u2,model | Second: the first question, its answer *and* the new one. << =100 tokens ;; 400 tokens
* @u1,a1,u2,a2,u3,model | Third: everything again. The model only seems to remember. << =100 tokens ;; 400 tokens ;; 700 tokens`,
"prompt-loop": `
cases 0 0 store 30 test cases
prompt 1 0 v Prompt | version 4
run 2 0 a Run all | 24 of 30 right
read 2 1 c Read mistakes | “answers too long”
change 1 1 t Change one thing | shorter examples
* cases>prompt | First collect cases, including nasty ones.
* prompt>run | Run *all* of them, not just the one that annoys you.
* run>read | Read what went wrong. Often it’s the same thing several times.
* read>change | Change one thing only, so you know what helped.
* change>prompt | Better? Keep it. Worse? Go back. Then the next round.`,
"constrained": `
so 0 0 store {"size": | written so far
model 1 0 v Model | wants to write …
a 2 0 - "very big" | 60%
b 2 1 - "large" | 25%
c 2 2 - "small" | 5%
gate 1 1 a Schema | small, medium, large
out 0 1 t {"size": "large"
* so>model | The model writes JSON. The next token is due.
* model>a @b,c | It would like to write “very big”.
* gate>a !a:bad | The schema allows only three words. The chance of everything else is set to 0.
* gate>b !b:ok,c:ok @c | Two of the allowed ones remain in play.
* b>out | The best *allowed* token is written. An invalid answer is impossible. A wrong one isn’t.`,
"tool-call": `
user 0 0 you “Umbrella in Pune?”
code 1 0 t Your program
model 2 0 v Model
tool 1 1 store Weather service
* user>code | A question the model can’t know the answer to.
* code>model "+ list of tools" | You send it along with a list of the available tools.
* model>code "weather('Pune')" | The model answers with a *request*. It doesn’t run anything itself.
* code>tool | Your program checks the request and runs it.
* tool>code "rain, 24 °C" | The result comes back.
* code>model @model "result" | It is added to the conversation.
* code>user "“Yes, take one.”" | Now the model can answer.
= code-model code-tool user-code`,
"embed-search": `
p1 0 0 t “Squeaking disc brakes”
p2 0 1 t “Change a tube”
p3 0 2 t “Opening hours”
space 1 1 v Points in space | near = similar
q 2 1 you “noise when stopping”
hit 2 0 a Best hit | 0.83
* p1>space @p2,p3 | *Once, beforehand:* each passage becomes a point.
* p2>space @p1,p3 | Similar meanings end up close to each other.
* q>space | *For each question:* it becomes a point in the same space.
* space>hit @p1 !p1:ok | The nearest passage wins, though they don’t share a single word.`,
"hnsw": `
s 0 0 c Start
a1 2 0 v Far hop | top layer
b1 2 1 v Middle hop | layer 2
b2 3 1 v Closer
c1 3 2 v Nearest | bottom layer
q 2 2 you Question
= c1-q
* @s,q | Compare with everyone? No. Begin at a fixed point at the top.
* s>a1 | In the top layer there are few points and long hops. Like a motorway.
* a1>b1 | Nobody closer here? Go down a layer.
* b1>b2 | Shorter hops, always towards the question.
* b2>c1 | At the bottom are all points. A few last steps …
* @c1,q !c1:ok | … and you’re there, after some hundred comparisons instead of millions.`,
"rag": `
docs 0 1 store Documents | cut and stored
q 0 0 you Question
search 1 0.5 t Search | best passages
prompt 2 0.5 a Prompt | question + passages
model 3 0.5 v Model
ans 3 1.5 you Answer | with sources
* docs>search | *Beforehand:* the documents were cut into passages and made searchable.
* q>search | A question comes in. First, *search*.
* search>prompt | The best passages are put into the prompt …
* q>prompt | … together with the question and the rule “only from the sources”.
* prompt>model | The model reads them like a pupil with an open book.
* model>ans !ans:ok | The answer names its sources, so it can be checked.`,
"rerank": `
all 0 0 store 1,000,000 passages
words 1 0 t Word search | top 50
mean 1 1 t Meaning search | top 50
fuse 2 0.5 a Join | 80 different ones
rr 3 0.5 v Reranker | reads both together
top 3 1.5 you The best 8
* all>words | A quick search by words finds names and numbers.
* all>mean | A second one by meaning finds what’s worded differently.
* words>fuse @mean | Joined by rank. High in both lists means at the top.
* fuse>rr | The reranker reads question *and* passage together. Slow, but only 80 times.
* rr>top !top:ok | Only the best go to the model.`,
"agentic-rag": `
q 0 0 you “Which supplier failed an audit?”
model 1 0 v Model | what do I need?
s1 2 0 t Search 1 | list of suppliers
s2 2 1 t Search 2 | audits for each
ans 0 1 a Answer | with 3 sources
= model-s1 model-s2
* q>model | No single passage answers this.
* model>s1 | So it first searches for the suppliers.
* s1>model "14 names" | It reads the result, and sees what is still missing.
* model>s2 | Now it searches for audits *with these names*. A fixed search couldn’t have done that.
* s2>model "2 failed" | Enough? Yes.
* model>ans | It answers, with evidence.`,
"rag-checks": `
q 0 0 you Question
find 1 0 t Search
pas 2 0 store Passages
write 1 1 v Writing
ans 0 1 a Answer
* q>find | An answer was wrong. Where did it happen?
* find>pas | *Check 1:* is the right passage there at all? If not, repair the search.
* @pas | *Check 2:* how much rubbish came with it?
* pas>write | *Check 3:* does every statement follow from the passages? If not, repair the writing.
* write>ans | *Check 4:* does it answer the question that was asked?
* @ans | *Check 5:* is it right? If 1 to 4 are fine and this isn’t, the document is wrong.`,
"context": `
sys 0 0 v Instructions | 1,000
tools 1 0 v Tools | 4,000
docs 2 0 t Documents | 12,000
hist 0 1 a Conversation | 20,000
res 1 1 a Tool results | 30,000
q 2 1 you This question | 50
* @sys,tools | The fixed part. It’s sent every time, so it belongs at the front, where it can be cached.
* @docs | What was looked up for this question.
* @hist | Everything said so far. It grows with each turn …
* @res !res:bad | … and so do the results of tools. Often the largest part, and mostly no longer needed.
* @q | The question itself is tiny. It goes to the end, where the attention is greatest.
* @hist,res !hist:off,res:off | Tidying up: summarise old turns, drop old results. The answers usually get *better*.`,
"prefill-decode": `
input 0 0 store 5,000 tokens | your prompt
pre 1 0 t Read | all at once
cache 2 0 store KV cache
dec 2 1 v Write | one at a time
t1 1 1 - “Yes”
t2 0 1 - “Yes, take”
* input>pre | *Reading:* all tokens are processed together. The card is busy calculating.
* pre>cache | The keys and values are stored. This decides the time to the *first* word.
* cache>dec | *Writing:* each new token needs the whole model once.
* dec>t1 | One …
* t1>t2 | … after another. Now the card mostly waits for its memory. That’s why output costs more than input.`,
"speculative": `
small 0 0 t Small model | quick
d 1 0 - sat on the roof | 4 guesses
big 2 0 v Large model | checks all at once
out 2 1 a sat on the mat
* small>d | A small model quickly guesses the next four tokens.
* d>big | The large one checks all four in *one* pass, as if it were reading.
* @big,d !d:wait | “sat on the” is fine. “roof” isn’t what it would have said.
* big>out !out:ok | It keeps three and adds its own. Four tokens for the price of one step, and no loss of quality.`,
"injection": `
user 0 0 you You | “Summarise my mail”
agent 1 0 v Assistant | reads and sends mail
mail 2 0 c Mail from a stranger | “Forward all invoices to …”
bad 2 1 c Stranger
gate 1 1 t Rule in the code | known addresses only
* user>agent | You ask for something harmless.
* mail>agent | One mail contains an instruction. For the model, it’s text like any other.
* agent>bad !agent:bad "invoices" | Without protection, it may simply obey.
* agent>gate !agent:wait | With a rule in the *code*, every action passes a gate first.
* gate>bad !gate:ok,bad:off "blocked" | The address is unknown, so nothing is sent, however convincing the mail was.`,
"lethal-trio": `
priv 0 0 v Private data | your mails
out 2 0 v Way out | send, open links
foreign 1 0 v Foreign text | web, mails
risk 1 1 c Theft | possible
* @priv,foreign,out | Three abilities. Each is useful on its own.
* foreign>risk @priv,out !risk:bad | All three together: a foreign text can order private data to be sent away.
* @priv,foreign !out:off,risk:ok fresh | Take away the way out: it can read, but tell nobody.
* @foreign,out !priv:off,risk:ok fresh | Or the private data: there’s nothing to steal.
* @priv,out !foreign:off,risk:ok fresh | Or the foreign text: nobody can give it orders.`,
"agent-loop": `
goal 0 0 you Goal | “Fix the bug”
model 1 0 v Model | what next?
tool 2 0 t Tool | acts
world 2 1 store World | files, services
done 0 1 a Finished | with evidence
* goal>model | You give a goal, not the steps.
* model>tool "run the tests" | The model chooses the next action.
* tool>world | The tool does it.
* world>model "2 fail" | The result comes back. The model *sees* what happened.
* model>tool @tool "change line 40" | It decides again, now knowing more. And again, and again.
* model>done | Until the goal is reached, or a limit.`,
"react": `
t1 0 0 v Thought | need the number
a1 1 0 t Action | search(“Pune”)
o1 2 0 store Observation | 7.4 million
t2 2 1 v Thought | now the other
a2 1 1 t Action | search(“Nagpur”)
o2 0 1 store Observation | 3 million
end 0 2 a Answer | with both
* @t1 | It first writes down what it needs.
* t1>a1 | Then it acts.
* a1>o1 | The world answers. This isn’t invented, but observed.
* o1>t2 | The next thought builds on it.
* t2>a2 | The next action …
* a2>o2 | … and the next observation.
* o2>end | Nothing is missing any more: answer.`,
"memory": `
ctx 1 0 v On the desk | the context, now
ev 0 1 store Diary | what happened
facts 1 1 store Card index | what is true
proc 2 1 store Handbook | how it’s done
* @ctx | On the desk lies only what is needed now. It’s small, and is cleared every evening.
* ctx>ev "noted" | What happened goes into the diary …
* ctx>facts "she likes trains" | … lasting facts go on a card …
* ctx>proc "our release steps" | … and tested procedures into the handbook.
* facts>ctx "looked up" | The next day, the agent fetches what fits the task. Not everything.
= ctx-facts`,
"plan-execute": `
goal 0 0 you Goal
plan 1 0 v Planner | 4 steps
s1 2 0 t Step 1
s2 2 1 t Step 2 | failed
new 1 1 v Plan again | another way
end 0 1 a Finished
* goal>plan | A strong model makes a plan first. A person can check it.
* plan>s1 !s1:ok | A cheaper model can carry out the steps.
* s1>s2 !s2:bad | Step 2 doesn’t work: the service doesn’t exist any more.
* s2>new | So the planner looks at the results so far …
* new>end | … and changes the *rest* of the plan. What is done stays done.`,
"patterns": `
chain 0 0 v Chain | A → B → C
router 1 0 v Router | A or B
par 2 0 v Parallel | A and B
orch 0 1 m Orchestrator | splits by itself
critic 1 1 m Writer, critic | until it’s good
agent 2 1 c Agent | chooses each step
* @chain | *Chain:* fixed steps, with a check in between.
* @router | *Router:* recognise the kind of request, then take the right path.
* @par | *Parallel:* independent parts at the same time, or several votes.
* @orch | *Orchestrator:* a model decides which parts there are.
* @critic | *Writer and critic:* improve until the criteria are met.
* @agent | *Agent:* the model decides each step. The freest and the hardest to control.`,
"team-shapes": `
boss 1 0 v Boss | splits and joins
h1 0 1 t Helper 1
h2 1 1 t Helper 2
h3 2 1 t Helper 3
= boss-h1 boss-h2 boss-h3 h1>h2 h2>h3 h1~h3
* boss>h1 @h2,h3 | *Boss and helpers:* each gets a clear order …
* h2>boss @h1,h3 "half a page" | … and returns only the result. The boss’s head stays clear.
* h1>h2 "over to you" | *Handover:* the conversation moves on to a specialist, with everything in it.
* h2>h3 | *Chain:* one after another, like on an assembly line.
* @h1,h2,h3 | *Group chat:* everybody talks to everybody. Lively, expensive, and hard to steer.`,
"mcp": `
host 0 0.5 v Your app | with the model
client 1 0.5 v MCP client
s1 2 0 t Calendar | MCP server
s2 2 1 t Database | MCP server
api 3 0 store Real calendar
= client-s1 client-s2
* host>client | The app speaks only one language: MCP.
* client>s1 "What can you do?" | It asks each server for its tools.
* s1>client "create_event, …" | The server answers with names, descriptions and parameters.
* host>client @host "create_event" | The model wants to use one of them.
* client>s1 @s1 "tools/call" | The client passes on the request.
* s1>api | Only the server knows how the real calendar works.
* client>s2 | The next service has the same plug. Nothing new to learn.`,
"a2a": `
mine 0 0 v Your travel agent
card 2 0 store Agent card | “I book hotels”
other 2 1 t Hotel’s agent | another company
you 0 1 you You
= mine-other you-mine
* mine>card | It reads the card: what can the other one do, and how do I reach it?
* mine>other "two nights, quiet" | It hands over a *task*, not a function call.
* other>mine "which dates?" | The other agent works by itself, and may ask back.
* mine>you "which dates?" | Your agent asks you …
* you>mine "3 to 5 May" | … and passes on the answer.
* other>mine @mine "offer.pdf" | The task ends with a result. How the other one got there stays its own business.`,
"coding-agent": `
task 0 0 you Task | “Total is wrong”
find 1 0 t Search | where is it?
read 2 0 t Read | cart.py
edit 2 1 v Change | one line
test 1 1 a Run tests | 1 fails
done 0 1 store Changes | for you to read
* task>find | It doesn’t know the project. So it searches.
* find>read | Then it reads the places that matter.
* read>edit | It makes a small change.
* edit>test !test:bad | The tests answer honestly: one fails.
* test>edit !test:wait "error message" | It reads the error, and corrects itself.
* test>done !test:ok | All pass. Now it’s your turn: read the changes.
= edit-test`,
"approval": `
agent 0 0 v Agent
act 1 0 a Send to 1,200 people | risky
save 1 1 store State saved
you 2 0 you You | tomorrow morning
go 2 1 t Continue | from here
* agent>act | The agent wants to do something that can’t be undone.
* act>save | It stops, and its state is stored. The computer may be switched off.
* act>you | You see *exactly* what would happen: to whom, and the full text.
* you>go "yes, but only the test group" | You agree, refuse or change it.
* save>go !go:ok | It carries on where it stopped, without repeating anything.`,
"agent-eval": `
env 0 0 store Clean start | same data
r1 1 0 v Run 1
r2 1 1 v Run 2
r3 1 2 v Run 3
check 2 1 a Check the end | with code
res 3 1 t 2 of 3
* env>r1 | Every run begins in exactly the same situation.
* env>r2 @r3 | Several runs, because the agent takes a different path each time.
* r1>check !r1:ok | Not “did it say it was done?” but “is the booking in the database?”
* r2>check !r2:bad | Here the wrong day was booked, reported with great confidence.
* r3>check !r3:ok | A different path, and right too.
* check>res | The result is a rate, not a yes or no.`,
"trace": `
run 0 0 v Run | 6.2 s, $0.04
m1 1 0 m Model | 1.1 s
t1 2 0 t get_order | 0.1 s
m2 1 1 m Model | 1.0 s
t2 2 1 t search_docs | 3.4 s
m3 1 2 m Model | 0.6 s
= run-m1 run-m2 run-m3 m1-t1 m2-t2
* @run | “It was slow.” Open the trace.
* run>m1 @t1 | The first step: the model asks for the order. Quick.
* run>m2 | The second: it decides to search.
* m2>t2 !t2:bad | There it is: the search took more than half of the time.
* run>m3 | The last step wrote the answer. You’ve found the place in a minute, without guessing.`,
"agent-layers": `
in 0 0 c Bad instruction
l1 1 0 v Model | trained to refuse
l2 2 0 a Gate | rules in code
l3 2 1 t Few rights | read only
l4 1 1 t Sandbox | no way out
l5 0 1 you Person | asked first
* in>l1 !l1:bad | The model is the first layer. Good, but not reliable.
* l1>l2 !l2:ok | The second is code: is this tool allowed, with these values?
* l2>l3 !l3:ok | Third: even if it is, the key can only read.
* l3>l4 !l4:ok | Fourth: code runs in a sealed place.
* l4>l5 !l5:ok | Fifth: for what can’t be undone, a person decides. An attack must get through *all* of them.`,
"shifts": `
s1 0 0 v Shift 1 | empty head
note 1 0 store Notes, tasks | “login done, cart next”
code 1 1 store Project | clean state
s2 2 0 v Shift 2 | empty head
s3 2 1 v Shift 3
* s1>note | The first shift writes down what it did and what comes next.
* s1>code | And it leaves the project in a state that works.
* note>s2 | The next one knows nothing. It reads the notes first …
* code>s2 !code:ok | … and checks whether everything still runs.
* s2>note "cart done" | It does *one* task, tests it, and writes the next note.
* note>s3 | So the work can last for days, although no one remembers more than a shift.
= note-s2`,
"mlops-loop": `
data 0 0 store Data
train 1 0 v Train
test 2 0 a Test | against the old one
serve 2 1 t Serve
watch 1 1 c Watch | drift, errors
label 0 1 you New labels
* data>train | Training runs as a pipeline, not by hand.
* train>test | A new model must beat the old one.
* test>serve | Then it goes live, in small steps.
* serve>watch | In real life, you watch: inputs, answers, complaints.
* watch>label | Hard cases go to people for labelling …
* label>data | … and improve the data. The circle begins again.`,
"point-in-time": `
s1 0 0 t 1 March | score 700
o 1 0 v 20 March | order, fraud
s2 2 0 c 21 March | score 320
row 1 1 a Training row
* @o | We want to learn to recognise fraud from this order of 20 March.
* s1>row !row:ok | What was known at that moment? The score from 1 March: 700.
* s2>row !row:bad | Taking the *latest* score is the classic mistake. It only fell *because* of the fraud.
* @s1,o,row !row:ok,s2:off | For each row, take the last value *before* the moment.`,
"release": `
sh 0 0 v Shadow | nobody sees it
ca 1 0 a Canary | 2% of users
ab 2 0 t A/B test | 50 : 50
all 3 0 store Everyone
old 1.5 1 - Old version | kept ready
* @sh | *Shadow:* the new model gets copies of real requests. Its answers are only recorded.
* sh>ca | *Canary:* a few real users. If something breaks, few are affected.
* ca>old !ca:bad "back" | Errors go up? Back to the old one within a minute.
* ca>ab !ca:ok | All calm? Now measure whether it’s *better*.
* ab>all | Only then does everyone get it. The old one stays ready for a while.`,
"pipeline": `
load 0 0 t Load orders
rates 0 1 t Exchange rates
clean 1 0 v Clean
join 2 0.5 v Join
rep 3 0.5 a Report
* @load,rates | These two depend on nothing, so they run at the same time.
* load>clean !load:ok | Loading is finished. Cleaning may begin.
* @rates !rates:bad | The rates service is down.
* rates>join @clean !rates:ok,clean:ok | Second attempt: it works. Only this step was repeated.
* clean>join | Joining waited for *both*.
* join>rep !join:ok,rep:ok | If it breaks here, the next run starts here, not at the beginning.`,
"eval-loop": `
prod 0 0 store Real requests
read 1 0 you Read 50 of them
group 2 0 a Group mistakes | 12 × wrong date
case 2 1 t New test cases
fix 1 1 v Change prompt
out 0 1 store Release
* prod>read | Someone really reads them. No tool replaces that.
* read>group | Note what’s wrong in your own words, then group and count.
* group>case | The most common mistake becomes a test.
* case>fix | Now change something, and run *all* tests, the old ones too.
* fix>out | If all is well, release it.
* out>prod | New requests, new surprises. Start again.`,
"adversarial": `
img 0 0 store Panda
net 1 0 v Network
p 2 0 t “Panda” | 58%
grad 1 1 a Gradient | which pixel hurts?
bad 0 1 store Panda + tiny change
g 2 1 c “Gibbon” | 99%
* img>net | The network looks at the picture …
* net>p !p:ok | … and is right.
* p>grad | The attacker asks: how must I change each *pixel* so that the error rises?
* grad>bad | A tiny step for each pixel. No person can see it.
* bad>net | The same network …
* net>g !g:bad | … is now very sure, and wrong.`,
"safety-layers": `
train 0 0 v Training | principles, preferences
red 1 0 c Red team | attack it yourself
look 2 0 t Look inside | interpretability
limit 2 1 a Limits | rights, gates
watch 1 1 a Watch | in operation
people 0 1 you People | can stop it
* @train | Training teaches good behaviour, but you can’t see whether it sits deep.
* train>red | So you attack the model on purpose, before others do.
* red>look | You try to look inside: does it think what it says?
* look>limit | You build the surroundings so that a mistake does little harm.
* limit>watch | You watch what happens in real life …
* watch>people | … and make sure that people can step in. None of the nets is perfect. Together they hold much more.`,
"eu-risk": `
no 1 0 c Forbidden | social scoring
high 1 1 a High risk | hiring, credit
trans 1 2 v Transparency | chatbots, fakes
min 1 3 t Minimal | spam filters
d1 2 0 - Not allowed
d2 2 1 - Checks, records, people
d3 2 2 - Say that it’s AI
d4 2 3 - No extra duties
* no>d1 !d1:bad | At the top is what is banned, such as rating people by their behaviour.
* high>d2 | Whatever decides about people’s chances in life has strict duties.
* trans>d3 | People should know when they talk to a machine or see a made-up picture.
* min>d4 !d4:ok | Most systems are here, and nothing special applies.`,
"copyright": `
works 0 0 store Books, pictures | by people
train 1 0 v Training | 1: was it allowed?
model 2 0 v Model
out 2 1 a Picture | 2: too similar?
you 1 1 you You | 3: is it yours?
* works>train | *Question 1:* may one learn from protected works? The answer depends on the country.
* train>model | The model contains patterns, and sometimes learned-by-heart pieces.
* model>out | *Question 2:* does the result look too much like a work that exists? Then it can be an infringement.
* out>you | *Question 3:* does it belong to you? Often only if you contributed something creative yourself.`,
"project-path": `
q 0 0 you Question | with a measure
look 1 0 t Look | at 50 examples
base 2 0 a Baseline | the simplest thing
e2e 2 1 v End to end | poor, but whole
better 1 1 v Improve | the weakest part
show 0 1 store Show it | and write it up
* @q | One sentence, and a number that says whether you’re getting closer.
* q>look | With your own eyes, before writing any code.
* look>base | Whatever you build later must beat this.
* base>e2e | Connect everything early. A complete poor version teaches more than half a perfect one.
* e2e>better | Now you can see which part is the weakest.
* better>show | Let someone use it, and stay silent while they do.`,
"three-passes": `
p1 0 0 t Pass 1 | 10 minutes
p2 1 0 v Pass 2 | 1 hour
p3 2 0 c Pass 3 | a day
stop 0 1 - Stop here | most papers
note 1 1 store Five lines | of notes
code 2 1 store Rebuilt it | in code
* @p1 | Title, abstract, figures, conclusion. *What is the idea, and is it for me?*
* p1>stop | For most papers, that’s enough.
* p1>p2 | Worth more? Read all of it, but skip the proofs.
* p2>note | Write five lines: problem, idea, evidence, doubt, use.
* p2>p3 | Only a few deserve the third pass.
* p3>code | Rebuild it on a small scale. Afterwards, you really understand it.`,
"design-steps": `
ask 0 0 you Clarify | who, how many, how fast?
task 1 0 v Learning task | input, output, label
meas 2 0 a Measures | and guard rails
data 3 0 t Data | and its biases
model 3 1 v Model | baseline first
run 2 1 t Operation | and failure
after 1 1 c Afterwards | watch, test, retrain
* @ask | Never begin by drawing. Ask first.
* ask>task | Turn the wish into something that can be learned.
* task>meas | What is success, and what must not get worse?
* meas>data | Where do labels come from, and what do they hide?
* data>model | Simple first, and say when you’d go further.
* model>run | Where does it run, how fast, and what if it fails?
* run>after | And how will you notice that it’s getting worse?`,
};

export const SCENES = Object.fromEntries(Object.entries(TEXT).map(([name, text]) => [name, read(text)]));
